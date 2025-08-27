"""
Hybrid Retriever v2.0
Sistema de recuperación híbrido optimizado que combina múltiples estrategias
"""

import time
import logging
import threading
from typing import List, Dict, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

import sys
import os
from pathlib import Path

# Agregar directorio base al path
base_dir = Path(__file__).parent.parent
sys.path.insert(0, str(base_dir))

from models.embedding_manager import EmbeddingManager, EmbeddingConfig
from models.reranker_optimized import OptimizedReranker, RerankerConfig, RerankerStrategy
from classifiers.smart_classifier import SmartClassifier, ClassifierConfig, QueryIntent
from bm25_index import BM25Index
from faiss_vector_store import FAISSVectorStore, FAISSConfig
from utils import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


class RetrievalStrategy(Enum):
    """Estrategias de recuperación disponibles"""
    BM25_ONLY = "bm25_only"
    VECTOR_ONLY = "vector_only"
    HYBRID_BALANCED = "hybrid_balanced"
    HYBRID_SEMANTIC = "hybrid_semantic"
    HYBRID_KEYWORD = "hybrid_keyword"
    ADAPTIVE = "adaptive"


class FusionMethod(Enum):
    """Métodos de fusión de resultados"""
    RRF = "rrf"                    # Reciprocal Rank Fusion
    WEIGHTED_SUM = "weighted_sum"  # Suma ponderada
    MAX_SCORE = "max_score"        # Score máximo
    LEARNED = "learned"            # Fusión aprendida


@dataclass
class RetrieverConfig:
    """Configuración para el retriever híbrido"""
    # Estrategia principal
    default_strategy: RetrievalStrategy = RetrievalStrategy.ADAPTIVE
    fusion_method: FusionMethod = FusionMethod.RRF
    
    # Parámetros de recuperación
    max_candidates: int = 50
    final_top_k: int = 10
    min_score_threshold: float = 0.1
    
    # Pesos para fusión
    bm25_weight: float = 0.4
    vector_weight: float = 0.6
    semantic_boost: float = 1.2
    keyword_boost: float = 1.1
    
    # Configuraciones de componentes
    embedding_config: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    reranker_config: RerankerConfig = field(default_factory=RerankerConfig)
    classifier_config: ClassifierConfig = field(default_factory=ClassifierConfig)
    
    # Optimizaciones
    enable_query_expansion: bool = True
    enable_semantic_filtering: bool = True
    enable_adaptive_weights: bool = True
    cache_enabled: bool = True
    
    # Métricas
    enable_metrics: bool = True


@dataclass
class RetrievalResult:
    """Resultado de recuperación"""
    documents: List[Tuple[Dict[str, Any], float]]
    strategy_used: str  # Cambiado de RetrievalStrategy a str
    fusion_method_used: FusionMethod
    query_intent: Optional[QueryIntent] = None
    processing_time_ms: float = 0.0
    component_times: Dict[str, float] = field(default_factory=dict)
    total_candidates: int = 0
    cache_hit: bool = False


@dataclass
class RetrieverMetrics:
    """Métricas del retriever"""
    total_retrievals: int = 0
    cache_hits: int = 0
    avg_processing_time_ms: float = 0.0
    avg_candidates_retrieved: float = 0.0
    strategy_usage: Dict[RetrievalStrategy, int] = field(default_factory=dict)
    intent_distribution: Dict[QueryIntent, int] = field(default_factory=dict)
    component_performance: Dict[str, float] = field(default_factory=dict)
    
    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + (self.total_retrievals - self.cache_hits)
        return self.cache_hits / total if total > 0 else 0.0


class QueryExpander:
    """Expandir consultas para mejorar recuperación"""
    
    def __init__(self, segments: List[Dict]):
        self.segments = segments
        self._term_frequencies = self._build_term_frequencies()
    
    def _build_term_frequencies(self) -> Dict[str, int]:
        """Construye frecuencias de términos del corpus"""
        term_freq = {}
        for segment in self.segments:
            text = segment.get('texto_completo', '').lower()
            words = text.split()
            for word in words:
                if len(word) > 3:  # Solo palabras significativas
                    term_freq[word] = term_freq.get(word, 0) + 1
        return term_freq
    
    def expand_query(self, query: str, max_expansions: int = 3) -> str:
        """Expande la consulta con términos relacionados"""
        query_terms = query.lower().split()
        
        # Encontrar términos relacionados
        related_terms = []
        for term in query_terms:
            # Buscar términos que contengan el término original
            for corpus_term, freq in self._term_frequencies.items():
                if (term in corpus_term and 
                    len(corpus_term) > len(term) and 
                    freq > 5):  # Mínima frecuencia
                    related_terms.append(corpus_term)
        
        # Agregar términos más frecuentes
        related_terms.sort(key=lambda x: self._term_frequencies[x], reverse=True)
        expansions = related_terms[:max_expansions]
        
        if expansions:
            expanded_query = f"{query} {' '.join(expansions)}"
            logger.debug(f"Query expandida: {query} -> {expanded_query}")
            return expanded_query
        
        return query


class AdaptiveWeightCalculator:
    """Calcula pesos adaptativos basado en el tipo de consulta"""
    
    @staticmethod
    def calculate_weights(query: str, intent: Optional[QueryIntent], 
                         query_length: int) -> Tuple[float, float]:
        """
        Calcula pesos BM25 vs Vector basado en características de la consulta
        
        Returns:
            Tuple (bm25_weight, vector_weight)
        """
        # Pesos base
        bm25_weight = 0.4
        vector_weight = 0.6
        
        # Ajustar basado en intención
        if intent:
            if intent == QueryIntent.SPECIFIC_ARTICLE:
                # Consultas específicas favorecen BM25
                bm25_weight = 0.7
                vector_weight = 0.3
            elif intent == QueryIntent.CONCEPTUAL:
                # Consultas conceptuales favorecen vectores
                bm25_weight = 0.3
                vector_weight = 0.7
            elif intent == QueryIntent.PROCEDURAL:
                # Balance para procedimientos
                bm25_weight = 0.5
                vector_weight = 0.5
        
        # Ajustar basado en longitud de consulta
        if query_length < 3:
            # Consultas cortas favorecen BM25
            bm25_weight += 0.1
            vector_weight -= 0.1
        elif query_length > 10:
            # Consultas largas favorecen vectores
            bm25_weight -= 0.1
            vector_weight += 0.1
        
        # Ajustar basado en presencia de números/artículos
        if any(c.isdigit() for c in query):
            bm25_weight += 0.15
            vector_weight -= 0.15
        
        # Normalizar
        total = bm25_weight + vector_weight
        return bm25_weight / total, vector_weight / total


class HybridRetrieverV2:
    """
    Retriever híbrido optimizado que combina BM25, búsqueda vectorial,
    clasificación inteligente y reranking con múltiples estrategias
    """
    
    def __init__(self, config: RetrieverConfig, segments: List[Dict]):
        self.config = config
        self.segments = segments
        self.metrics = RetrieverMetrics()
        
        # Componentes principales
        self.embedding_manager = None
        self.vector_store = None
        self.bm25_index = None
        self.classifier = None
        self.reranker = None
        self.query_expander = None
        
        # Cache de resultados
        self._result_cache = {}
        self._cache_lock = threading.RLock()
        
        # Inicializar componentes
        self._initialize()
    
    def _initialize(self):
        """Inicializa todos los componentes del retriever"""
        logger.info("Inicializando HybridRetrieverV2...")
        
        try:
            # Inicializar embedding manager
            self.embedding_manager = EmbeddingManager(self.config.embedding_config)
            logger.info("EmbeddingManager inicializado")
            
            # Inicializar vector store
            self._initialize_vector_store()
            
            # Inicializar BM25
            self.bm25_index = BM25Index(self.segments)
            logger.info("BM25Index inicializado")
            
            # Inicializar clasificador
            self.classifier = SmartClassifier(self.config.classifier_config)
            logger.info("SmartClassifier inicializado")
            
            # Inicializar reranker
            self.reranker = OptimizedReranker(self.config.reranker_config)
            logger.info("OptimizedReranker inicializado")
            
            # Inicializar expansor de consultas
            if self.config.enable_query_expansion:
                self.query_expander = QueryExpander(self.segments)
                logger.info("QueryExpander inicializado")
            
            logger.info("HybridRetrieverV2 inicializado exitosamente")
            
        except Exception as e:
            logger.error(f"Error inicializando HybridRetrieverV2: {e}")
            raise
    
    def _initialize_vector_store(self):
        """Inicializa el vector store con configuración optimizada"""
        # Usar configuración basada en embedding manager
        faiss_config = FAISSConfig(
            model_name=self.config.embedding_config.model_name,
            dimension=384,  # all-MiniLM-L6-v2 dimension
            batch_size=self.config.embedding_config.batch_size,
            normalize=self.config.embedding_config.normalize_embeddings
        )
        
        self.vector_store = FAISSVectorStore(faiss_config)
        
        # Forzar indexación de segmentos para asegurar funcionamiento
        logger.info("Indexando segmentos en vector store...")
        self.vector_store.index_segments(self.segments)
        
        # Verificar que el índice funciona
        total_vectors = self.vector_store.index.ntotal if self.vector_store.index else 0
        logger.info(f"Vector store inicializado con {total_vectors} vectores")
    
    def retrieve(self, query: str, 
                top_k: Optional[int] = None,
                strategy: Optional[Union[RetrievalStrategy, str]] = None,
                filter_norms: Optional[List[str]] = None) -> RetrievalResult:
        """
        Recupera documentos usando la estrategia especificada
        
        Args:
            query: Consulta del usuario
            top_k: Número de documentos a retornar
            strategy: Estrategia de recuperación a usar (string o enum)
            filter_norms: Filtrar por normas específicas
        
        Returns:
            RetrievalResult con documentos y metadatos
        """
        start_time = time.time()
        component_times = {}
        
        # Configuración
        top_k = top_k or self.config.final_top_k
        
        # Convertir strategy string a enum si es necesario
        if isinstance(strategy, str):
            try:
                strategy = RetrievalStrategy(strategy)
            except ValueError:
                logger.warning(f"Estrategia no válida: {strategy}, usando default")
                strategy = self.config.default_strategy
        elif strategy is None:
            strategy = self.config.default_strategy
        
        try:
            # Verificar cache
            cache_key = self._get_cache_key(query, top_k, strategy, filter_norms)
            if self.config.cache_enabled:
                cached_result = self._get_cached_result(cache_key)
                if cached_result:
                    self.metrics.cache_hits += 1
                    self.metrics.total_retrievals += 1
                    cached_result.cache_hit = True
                    return cached_result
            
            # Clasificar consulta
            classify_start = time.time()
            classification = self.classifier.classify(query)
            component_times['classification'] = (time.time() - classify_start) * 1000
            
            # Determinar normas a usar (convertir a mayúsculas para coincidir con los datos)
            target_norms = filter_norms or [norm.upper() for norm in classification.norms]
            query_intent = classification.intent
            
            # Expandir consulta si está habilitado
            expanded_query = query
            if self.query_expander and self.config.enable_query_expansion:
                expand_start = time.time()
                expanded_query = self.query_expander.expand_query(query)
                component_times['query_expansion'] = (time.time() - expand_start) * 1000
            
            # Aplicar estrategia de recuperación
            if strategy == RetrievalStrategy.ADAPTIVE:
                strategy = self._select_adaptive_strategy(query, query_intent)
            
            # Recuperar candidatos
            retrieve_start = time.time()
            candidates = self._retrieve_with_strategy(
                expanded_query, strategy, target_norms, query_intent
            )
            component_times['retrieval'] = (time.time() - retrieve_start) * 1000
            
            # Reranking
            rerank_start = time.time()
            if len(candidates) > top_k:
                rerank_strategy = self._select_rerank_strategy(query_intent)
                candidates = self.reranker.rerank(
                    query, candidates, top_k, rerank_strategy
                )
            else:
                candidates = candidates[:top_k]
            component_times['reranking'] = (time.time() - rerank_start) * 1000
            
            # Crear resultado
            total_time = (time.time() - start_time) * 1000
            result = RetrievalResult(
                documents=candidates,
                strategy_used=strategy.value if isinstance(strategy, RetrievalStrategy) else str(strategy),
                fusion_method_used=self.config.fusion_method,
                query_intent=query_intent,
                processing_time_ms=total_time,
                component_times=component_times,
                total_candidates=len(candidates)
            )
            
            # Guardar en cache
            if self.config.cache_enabled:
                self._cache_result(cache_key, result)
            
            # Actualizar métricas
            self._update_metrics(result)
            
            logger.debug(f"Recuperación completada: {len(candidates)} docs en {total_time:.0f}ms")
            return result
            
        except Exception as e:
            logger.error(f"Error en recuperación: {e}")
            # Retornar resultado vacío en caso de error
            return RetrievalResult(
                documents=[],
                strategy_used=strategy.value if isinstance(strategy, RetrievalStrategy) else str(strategy),
                fusion_method_used=self.config.fusion_method,
                processing_time_ms=(time.time() - start_time) * 1000
            )
    
    def _retrieve_with_strategy(self, query: str, strategy: RetrievalStrategy,
                               target_norms: List[str], 
                               intent: Optional[QueryIntent]) -> List[Tuple[Dict, float]]:
        """Recupera documentos usando la estrategia especificada"""
        
        if strategy == RetrievalStrategy.BM25_ONLY:
            return self._retrieve_bm25(query, target_norms)
        
        elif strategy == RetrievalStrategy.VECTOR_ONLY:
            return self._retrieve_vector(query, target_norms)
        
        elif strategy == RetrievalStrategy.HYBRID_BALANCED:
            return self._retrieve_hybrid_balanced(query, target_norms)
        
        elif strategy == RetrievalStrategy.HYBRID_SEMANTIC:
            return self._retrieve_hybrid_semantic(query, target_norms)
        
        elif strategy == RetrievalStrategy.HYBRID_KEYWORD:
            return self._retrieve_hybrid_keyword(query, target_norms)
        
        else:
            # Fallback a híbrido balanceado
            return self._retrieve_hybrid_balanced(query, target_norms)
    
    def _retrieve_bm25(self, query: str, target_norms: List[str]) -> List[Tuple[Dict, float]]:
        """Recuperación solo con BM25"""
        results = self.bm25_index.search(query, self.config.max_candidates)
        
        # Filtrar por normas si es necesario
        if target_norms:
            results = [
                (doc, score) for doc, score in results
                if doc.get('norma_origen') in target_norms
            ]
        
        return results
    
    def _retrieve_vector(self, query: str, target_norms: List[str]) -> List[Tuple[Dict, float]]:
        """Recuperación solo vectorial"""
        filter_func = None
        if target_norms:
            filter_func = lambda doc: doc.get('norma_origen') in target_norms
        
        return self.vector_store.search(query, self.config.max_candidates, filter_func)
    
    def _retrieve_hybrid_balanced(self, query: str, target_norms: List[str]) -> List[Tuple[Dict, float]]:
        """Recuperación híbrida con pesos balanceados"""
        # Obtener resultados de ambas estrategias
        bm25_results = self._retrieve_bm25(query, target_norms)
        vector_results = self._retrieve_vector(query, target_norms)
        
        # Debug: Log results count
        logger.debug(f"Hybrid balanced - BM25: {len(bm25_results)}, Vector: {len(vector_results)}")
        
        # Verificar que tenemos resultados de ambas fuentes
        if not vector_results:
            logger.warning("Vector search returned no results, falling back to BM25 only")
            return bm25_results
        
        if not bm25_results:
            logger.warning("BM25 search returned no results, falling back to vector only")
            return vector_results
        
        # Fusionar resultados
        if self.config.fusion_method == FusionMethod.RRF:
            fused_results = reciprocal_rank_fusion(
                [bm25_results, vector_results], 
                top_k=self.config.max_candidates
            )
            logger.debug(f"RRF fusion produced {len(fused_results)} results")
            return fused_results
        else:
            return self._weighted_fusion(bm25_results, vector_results)
    
    def _retrieve_hybrid_semantic(self, query: str, target_norms: List[str]) -> List[Tuple[Dict, float]]:
        """Recuperación híbrida favoreciendo semántica"""
        bm25_results = self._retrieve_bm25(query, target_norms)
        vector_results = self._retrieve_vector(query, target_norms)
        
        # Aplicar boost semántico
        boosted_vector = [
            (doc, score * self.config.semantic_boost) 
            for doc, score in vector_results
        ]
        
        return reciprocal_rank_fusion(
            [bm25_results, boosted_vector],
            top_k=self.config.max_candidates
        )
    
    def _retrieve_hybrid_keyword(self, query: str, target_norms: List[str]) -> List[Tuple[Dict, float]]:
        """Recuperación híbrida favoreciendo keywords"""
        bm25_results = self._retrieve_bm25(query, target_norms)
        vector_results = self._retrieve_vector(query, target_norms)
        
        # Aplicar boost a keywords
        boosted_bm25 = [
            (doc, score * self.config.keyword_boost)
            for doc, score in bm25_results
        ]
        
        return reciprocal_rank_fusion(
            [boosted_bm25, vector_results],
            top_k=self.config.max_candidates
        )
    
    def _weighted_fusion(self, bm25_results: List[Tuple[Dict, float]],
                        vector_results: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        """Fusión ponderada de resultados"""
        combined_scores = {}
        
        # Normalizar scores a [0,1]
        bm25_scores = [score for _, score in bm25_results]
        vector_scores = [score for _, score in vector_results]
        
        bm25_max = max(bm25_scores) if bm25_scores else 1.0
        vector_max = max(vector_scores) if vector_scores else 1.0
        
        # Procesar resultados BM25
        for doc, score in bm25_results:
            doc_id = doc.get('id')
            normalized_score = score / bm25_max
            combined_scores[doc_id] = {
                'doc': doc,
                'bm25_score': normalized_score,
                'vector_score': 0.0
            }
        
        # Procesar resultados vectoriales
        for doc, score in vector_results:
            doc_id = doc.get('id')
            normalized_score = score / vector_max
            
            if doc_id in combined_scores:
                combined_scores[doc_id]['vector_score'] = normalized_score
            else:
                combined_scores[doc_id] = {
                    'doc': doc,
                    'bm25_score': 0.0,
                    'vector_score': normalized_score
                }
        
        # Calcular scores combinados
        results = []
        for doc_id, scores in combined_scores.items():
            combined_score = (
                scores['bm25_score'] * self.config.bm25_weight +
                scores['vector_score'] * self.config.vector_weight
            )
            results.append((scores['doc'], combined_score))
        
        # Ordenar por score
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:self.config.max_candidates]
    
    def _select_adaptive_strategy(self, query: str, 
                                 intent: Optional[QueryIntent]) -> RetrievalStrategy:
        """Selecciona estrategia adaptativamente"""
        query_length = len(query.split())
        
        # Estrategia basada en intención
        if intent == QueryIntent.SPECIFIC_ARTICLE:
            return RetrievalStrategy.HYBRID_KEYWORD
        elif intent == QueryIntent.CONCEPTUAL:
            return RetrievalStrategy.HYBRID_SEMANTIC
        elif intent == QueryIntent.PROCEDURAL:
            return RetrievalStrategy.HYBRID_BALANCED
        
        # Estrategia basada en longitud
        if query_length <= 3:
            return RetrievalStrategy.HYBRID_KEYWORD
        elif query_length >= 8:
            return RetrievalStrategy.HYBRID_SEMANTIC
        
        # Default a balanceado
        return RetrievalStrategy.HYBRID_BALANCED
    
    def _select_rerank_strategy(self, intent: Optional[QueryIntent]) -> RerankerStrategy:
        """Selecciona estrategia de reranking basada en intención"""
        if intent == QueryIntent.SPECIFIC_ARTICLE:
            return RerankerStrategy.RELEVANCE_SCORE
        elif intent == QueryIntent.CONCEPTUAL:
            return RerankerStrategy.CROSS_ENCODER
        elif intent == QueryIntent.COMPARATIVE:
            return RerankerStrategy.HYBRID
        else:
            return RerankerStrategy.CROSS_ENCODER
    
    def _get_cache_key(self, query: str, top_k: int, strategy: Union[RetrievalStrategy, str],
                      filter_norms: Optional[List[str]]) -> str:
        """Genera clave de cache para la consulta"""
        strategy_str = strategy.value if isinstance(strategy, RetrievalStrategy) else str(strategy)
        norms_str = "_".join(sorted(filter_norms)) if filter_norms else "all"
        return f"{query}_{top_k}_{strategy_str}_{norms_str}"
    
    def _get_cached_result(self, cache_key: str) -> Optional[RetrievalResult]:
        """Obtiene resultado del cache"""
        with self._cache_lock:
            return self._result_cache.get(cache_key)
    
    def _cache_result(self, cache_key: str, result: RetrievalResult):
        """Guarda resultado en cache"""
        with self._cache_lock:
            # Limitar tamaño del cache
            if len(self._result_cache) > 1000:
                # Eliminar 20% de entradas más antiguas
                keys_to_remove = list(self._result_cache.keys())[:200]
                for key in keys_to_remove:
                    del self._result_cache[key]
            
            self._result_cache[cache_key] = result
    
    def _update_metrics(self, result: RetrievalResult):
        """Actualiza métricas del retriever"""
        self.metrics.total_retrievals += 1
        
        # Actualizar tiempo promedio
        n = self.metrics.total_retrievals
        avg = self.metrics.avg_processing_time_ms
        self.metrics.avg_processing_time_ms = (
            (avg * (n - 1) + result.processing_time_ms) / n
        )
        
        # Actualizar candidatos promedio
        avg_candidates = self.metrics.avg_candidates_retrieved
        self.metrics.avg_candidates_retrieved = (
            (avg_candidates * (n - 1) + result.total_candidates) / n
        )
        
        # Actualizar distribución de estrategias
        strategy = result.strategy_used
        self.metrics.strategy_usage[strategy] = self.metrics.strategy_usage.get(strategy, 0) + 1
        
        # Actualizar distribución de intenciones
        if result.query_intent:
            intent = result.query_intent
            self.metrics.intent_distribution[intent] = self.metrics.intent_distribution.get(intent, 0) + 1
        
        # Actualizar rendimiento de componentes
        for component, time_ms in result.component_times.items():
            if component not in self.metrics.component_performance:
                self.metrics.component_performance[component] = time_ms
            else:
                current_avg = self.metrics.component_performance[component]
                self.metrics.component_performance[component] = (current_avg + time_ms) / 2
    
    def clear_cache(self):
        """Limpia el cache de resultados"""
        with self._cache_lock:
            self._result_cache.clear()
        logger.info("Cache del retriever limpiado")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Obtiene métricas del retriever"""
        return {
            "total_retrievals": self.metrics.total_retrievals,
            "cache_hit_rate": self.metrics.cache_hit_rate,
            "avg_processing_time_ms": self.metrics.avg_processing_time_ms,
            "avg_candidates_retrieved": self.metrics.avg_candidates_retrieved,
            "strategy_usage": {
                strategy.value if hasattr(strategy, 'value') else str(strategy): count 
                for strategy, count in self.metrics.strategy_usage.items()
            },
            "intent_distribution": {
                intent.value: count
                for intent, count in self.metrics.intent_distribution.items()
            },
            "component_performance": self.metrics.component_performance,
            "config": {
                "default_strategy": self.config.default_strategy.value,
                "fusion_method": self.config.fusion_method.value,
                "max_candidates": self.config.max_candidates,
                "final_top_k": self.config.final_top_k
            }
        }
    
    def optimize(self):
        """Optimiza todos los componentes del retriever"""
        logger.info("Optimizando HybridRetrieverV2...")
        
        # Optimizar componentes individuales
        if self.embedding_manager:
            self.embedding_manager.optimize()
        
        if self.reranker:
            self.reranker.optimize()
        
        if self.classifier:
            self.classifier.optimize()
        
        # Limpiar cache si es muy grande
        with self._cache_lock:
            if len(self._result_cache) > 500:
                self._result_cache.clear()
                logger.info("Cache de resultados limpiado")
        
        logger.info("Optimización de HybridRetrieverV2 completada")
    
    def clear_cache(self):
        """Limpia todos los caches"""
        with self._cache_lock:
            self._result_cache.clear()
        
        if self.embedding_manager:
            self.embedding_manager.clear_cache()
        
        if self.reranker:
            self.reranker.clear_cache()
        
        logger.info("Todos los caches limpiados")


# ============= Funciones de utilidad =============

def create_hybrid_retriever(
    segments: List[Dict],
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    default_strategy: str = "adaptive",
    cache_enabled: bool = True,
    max_candidates: int = 50,
    final_top_k: int = 10
) -> HybridRetrieverV2:
    """
    Factory function para crear un HybridRetrieverV2
    
    Args:
        segments: Lista de segmentos de documentos
        embedding_model: Modelo de embeddings a usar
        default_strategy: Estrategia por defecto
        cache_enabled: Habilitar cache
        max_candidates: Máximo de candidatos a recuperar
        final_top_k: Número final de documentos
    
    Returns:
        HybridRetrieverV2 configurado
    """
    embedding_config = EmbeddingConfig(
        model_name=embedding_model,
        cache_embeddings=cache_enabled
    )
    
    config = RetrieverConfig(
        default_strategy=RetrievalStrategy(default_strategy),
        max_candidates=max_candidates,
        final_top_k=final_top_k,
        cache_enabled=cache_enabled,
        embedding_config=embedding_config
    )
    
    return HybridRetrieverV2(config, segments)


if __name__ == "__main__":
    # Test del hybrid retriever
    import logging
    logging.basicConfig(level=logging.INFO)
    
    print("Testing HybridRetrieverV2...")
    
    # Test data
    test_segments = [
        {
            "id": "test_1",
            "texto_completo": "Los principios presupuestarios son fundamentales para el manejo fiscal",
            "numero_articulo": "4",
            "titulo_articulo": "Principios Presupuestarios",
            "norma_origen": "ley32185"
        },
        {
            "id": "test_2",
            "texto_completo": "El equilibrio presupuestario requiere ingresos igual a gastos",
            "numero_articulo": "5", 
            "titulo_articulo": "Equilibrio Fiscal",
            "norma_origen": "ley32185"
        }
    ]
    
    # Crear retriever
    retriever = create_hybrid_retriever(
        segments=test_segments,
        default_strategy="hybrid_balanced",
        cache_enabled=True,
        final_top_k=5
    )
    
    # Test retrieval
    query = "principios presupuestarios"
    result = retriever.retrieve(query, top_k=2)
    
    print(f"Retrieved {len(result.documents)} documents")
    print(f"Strategy used: {result.strategy_used.value}")
    print(f"Processing time: {result.processing_time_ms:.0f}ms")
    print(f"Cache hit: {result.cache_hit}")
    
    # Test cache (segunda consulta)
    result_cached = retriever.retrieve(query, top_k=2)
    assert result_cached.cache_hit, "Cache no funcionó"
    print("Cache test passed")
    
    # Mostrar métricas
    metrics = retriever.get_metrics()
    print(f"Metrics: {metrics}")
    
    print("\nHybridRetrieverV2 working correctly!")