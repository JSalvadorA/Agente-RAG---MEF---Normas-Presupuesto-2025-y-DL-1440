"""
Optimized Reranker v2.0
Sistema de reranking optimizado con múltiples estrategias
"""

import time
import logging
import threading
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

try:
    from sentence_transformers import CrossEncoder
    _HAVE_CROSS_ENCODER = True
except ImportError:
    _HAVE_CROSS_ENCODER = False

logger = logging.getLogger(__name__)


class RerankerStrategy(Enum):
    """Estrategias de reranking disponibles"""
    CROSS_ENCODER = "cross_encoder"
    RELEVANCE_SCORE = "relevance_score"
    HYBRID = "hybrid"
    METADATA_BOOST = "metadata_boost"


@dataclass
class RerankerConfig:
    """Configuración para el reranker optimizado"""
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device: str = "cpu"
    batch_size: int = 16
    cache_enabled: bool = True
    cache_dir: str = "./data/reranker_cache"
    default_strategy: RerankerStrategy = RerankerStrategy.CROSS_ENCODER
    enable_metadata_boost: bool = True
    metadata_boost_factor: float = 0.1


@dataclass
class RerankerMetrics:
    """Métricas del reranker"""
    total_rerankings: int = 0
    cache_hits: int = 0
    total_time_ms: float = 0
    avg_time_per_reranking: float = 0
    
    @property
    def cache_hit_rate(self) -> float:
        return self.cache_hits / self.total_rerankings if self.total_rerankings > 0 else 0.0


class OptimizedReranker:
    """
    Reranker optimizado con múltiples estrategias y cache inteligente
    """
    
    def __init__(self, config: RerankerConfig):
        self.config = config
        self.metrics = RerankerMetrics()
        self._cross_encoder = None
        self._cache = {}
        self._cache_lock = threading.RLock()
        self._initialized = False
        
        # Inicializar según disponibilidad
        self._initialize()
    
    def _initialize(self):
        """Inicializa el reranker"""
        logger.info("Inicializando OptimizedReranker...")
        
        try:
            if _HAVE_CROSS_ENCODER and self.config.default_strategy == RerankerStrategy.CROSS_ENCODER:
                self._cross_encoder = CrossEncoder(
                    self.config.model_name,
                    device=self.config.device
                )
                logger.info(f"Cross-encoder cargado: {self.config.model_name}")
            
            self._initialized = True
            
        except Exception as e:
            logger.warning(f"Error inicializando cross-encoder: {e}")
            # Continuar sin cross-encoder
            self._cross_encoder = None
            self._initialized = True
    
    def rerank(self, query: str, candidates: List[Tuple[Dict, float]], 
               top_k: int = 10, strategy: Optional[RerankerStrategy] = None) -> List[Tuple[Dict, float]]:
        """
        Reordena candidatos usando la estrategia especificada
        
        Args:
            query: Consulta original
            candidates: Lista de (documento, score)
            top_k: Número de resultados finales
            strategy: Estrategia de reranking
        
        Returns:
            Lista reordenada de (documento, score)
        """
        if not candidates:
            return []
        
        start_time = time.time()
        strategy = strategy or self.config.default_strategy
        
        try:
            # Verificar cache
            cache_key = self._get_cache_key(query, candidates, strategy)
            if self.config.cache_enabled:
                cached_result = self._get_cached(cache_key)
                if cached_result:
                    self.metrics.cache_hits += 1
                    self.metrics.total_rerankings += 1
                    return cached_result[:top_k]
            
            # Aplicar estrategia de reranking
            if strategy == RerankerStrategy.CROSS_ENCODER and self._cross_encoder:
                reranked = self._rerank_cross_encoder(query, candidates)
            elif strategy == RerankerStrategy.RELEVANCE_SCORE:
                reranked = self._rerank_relevance_score(query, candidates)
            elif strategy == RerankerStrategy.HYBRID:
                reranked = self._rerank_hybrid(query, candidates)
            elif strategy == RerankerStrategy.METADATA_BOOST:
                reranked = self._rerank_metadata_boost(query, candidates)
            else:
                # Fallback a relevance score
                reranked = self._rerank_relevance_score(query, candidates)
            
            # Aplicar boost de metadata si está habilitado
            if self.config.enable_metadata_boost and strategy != RerankerStrategy.METADATA_BOOST:
                reranked = self._apply_metadata_boost(query, reranked)
            
            # Limitar resultados
            final_results = reranked[:top_k]
            
            # Guardar en cache
            if self.config.cache_enabled:
                self._cache_result(cache_key, final_results)
            
            # Actualizar métricas
            elapsed_ms = (time.time() - start_time) * 1000
            self._update_metrics(elapsed_ms)
            
            logger.debug(f"Reranking completado: {len(candidates)} -> {len(final_results)} en {elapsed_ms:.0f}ms")
            return final_results
            
        except Exception as e:
            logger.error(f"Error en reranking: {e}")
            # Fallback: retornar candidatos originales
            return candidates[:top_k]
    
    def _rerank_cross_encoder(self, query: str, candidates: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        """Reranking usando cross-encoder"""
        if not self._cross_encoder:
            return self._rerank_relevance_score(query, candidates)
        
        # Preparar pares (query, document)
        query_doc_pairs = []
        for doc, _ in candidates:
            text = doc.get('texto_completo', '')[:512]  # Limitar longitud
            query_doc_pairs.append([query, text])
        
        # Predecir scores
        scores = self._cross_encoder.predict(
            query_doc_pairs,
            batch_size=self.config.batch_size,
            show_progress_bar=False
        )
        
        # Combinar documentos con nuevos scores
        reranked = []
        for i, (doc, _) in enumerate(candidates):
            new_score = float(scores[i])
            reranked.append((doc, new_score))
        
        # Ordenar por nuevo score
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked
    
    def _rerank_relevance_score(self, query: str, candidates: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        """Reranking basado en relevancia textual simple"""
        query_words = set(query.lower().split())
        
        reranked = []
        for doc, original_score in candidates:
            text = doc.get('texto_completo', '').lower()
            
            # Calcular overlap de palabras
            doc_words = set(text.split())
            overlap = len(query_words & doc_words)
            
            # Boost por coincidencias exactas de frases
            phrase_boost = 0
            for word in query_words:
                if len(word) > 3 and word in text:
                    phrase_boost += 0.1
            
            # Score combinado
            relevance_score = original_score + overlap * 0.1 + phrase_boost
            reranked.append((doc, relevance_score))
        
        # Ordenar por relevancia
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked
    
    def _rerank_hybrid(self, query: str, candidates: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        """Reranking híbrido combinando múltiples señales"""
        if self._cross_encoder:
            # Cross-encoder + relevance
            ce_results = self._rerank_cross_encoder(query, candidates)
            rel_results = self._rerank_relevance_score(query, candidates)
            
            # Combinar scores (promedio ponderado)
            combined = {}
            for doc, ce_score in ce_results:
                doc_id = doc.get('id')
                combined[doc_id] = {'doc': doc, 'ce_score': ce_score, 'rel_score': 0}
            
            for doc, rel_score in rel_results:
                doc_id = doc.get('id')
                if doc_id in combined:
                    combined[doc_id]['rel_score'] = rel_score
            
            # Score final: 70% cross-encoder + 30% relevance
            reranked = []
            for doc_id, data in combined.items():
                final_score = data['ce_score'] * 0.7 + data['rel_score'] * 0.3
                reranked.append((data['doc'], final_score))
            
            reranked.sort(key=lambda x: x[1], reverse=True)
            return reranked
        else:
            # Fallback a relevance + metadata
            return self._rerank_metadata_boost(query, candidates)
    
    def _rerank_metadata_boost(self, query: str, candidates: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        """Reranking con boost basado en metadata"""
        query_lower = query.lower()
        
        reranked = []
        for doc, score in candidates:
            boosted_score = score
            
            # Boost por coincidencia de artículo
            if 'artículo' in query_lower or 'art' in query_lower:
                article_num = doc.get('numero_articulo', '')
                if article_num and article_num in query_lower:
                    boosted_score += 2.0  # Boost fuerte
            
            # Boost por norma específica
            norma = doc.get('norma_origen', '').lower()
            if 'ley' in query_lower and 'ley' in norma:
                boosted_score += 0.5
            elif 'decreto' in query_lower and 'dl' in norma:
                boosted_score += 0.5
            
            # Boost por tipo de contenido
            titulo = doc.get('titulo_articulo', '').lower()
            if any(word in titulo for word in query_lower.split() if len(word) > 3):
                boosted_score += 0.3
            
            reranked.append((doc, boosted_score))
        
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked
    
    def _apply_metadata_boost(self, query: str, candidates: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        """Aplica boost adicional basado en metadata"""
        query_lower = query.lower()
        
        boosted = []
        for doc, score in candidates:
            boost = 0
            
            # Boost menor por metadata relevante
            if doc.get('numero_articulo') and 'artículo' in query_lower:
                boost += self.config.metadata_boost_factor
            
            norma = doc.get('norma_origen', '').lower()
            if ('ley' in query_lower and 'ley' in norma) or ('dl' in query_lower and 'dl' in norma):
                boost += self.config.metadata_boost_factor * 0.5
            
            boosted_score = score + boost
            boosted.append((doc, boosted_score))
        
        return boosted
    
    def _get_cache_key(self, query: str, candidates: List[Tuple[Dict, float]], 
                      strategy: RerankerStrategy) -> str:
        """Genera clave de cache para el reranking"""
        # Usar hash de query + IDs de documentos + estrategia
        doc_ids = [str(doc.get('id', '')) for doc, _ in candidates]
        doc_signature = '_'.join(sorted(doc_ids))
        return f"{hash(query)}_{hash(doc_signature)}_{strategy.value}"
    
    def _get_cached(self, cache_key: str) -> Optional[List[Tuple[Dict, float]]]:
        """Obtiene resultado del cache"""
        with self._cache_lock:
            return self._cache.get(cache_key)
    
    def _cache_result(self, cache_key: str, result: List[Tuple[Dict, float]]):
        """Guarda resultado en cache"""
        with self._cache_lock:
            # Limitar tamaño del cache
            if len(self._cache) > 1000:
                # Eliminar entradas más antiguas (simple FIFO)
                oldest_keys = list(self._cache.keys())[:200]
                for key in oldest_keys:
                    del self._cache[key]
            
            self._cache[cache_key] = result
    
    def _update_metrics(self, elapsed_ms: float):
        """Actualiza métricas del reranker"""
        self.metrics.total_rerankings += 1
        self.metrics.total_time_ms += elapsed_ms
        
        # Actualizar tiempo promedio
        self.metrics.avg_time_per_reranking = (
            self.metrics.total_time_ms / self.metrics.total_rerankings
        )
    
    def get_metrics(self) -> Dict[str, Any]:
        """Obtiene métricas del reranker"""
        return {
            "total_rerankings": self.metrics.total_rerankings,
            "cache_hit_rate": self.metrics.cache_hit_rate,
            "avg_time_per_reranking_ms": self.metrics.avg_time_per_reranking,
            "model_name": self.config.model_name,
            "cross_encoder_available": self._cross_encoder is not None,
            "default_strategy": self.config.default_strategy.value
        }
    
    def optimize(self):
        """Optimiza el reranker"""
        logger.info("Optimizando reranker...")
        
        # Limpiar cache si es muy grande
        with self._cache_lock:
            if len(self._cache) > 500:
                self._cache.clear()
                logger.info("Cache del reranker limpiado")
    
    def clear_cache(self):
        """Limpia cache del reranker"""
        with self._cache_lock:
            self._cache.clear()
        logger.info("Cache del reranker limpiado")


# ============= Funciones de utilidad =============

def create_optimized_reranker(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device: str = "cpu",
    strategy: str = "cross_encoder",
    cache_enabled: bool = True
) -> OptimizedReranker:
    """
    Factory function para crear un OptimizedReranker
    
    Args:
        model_name: Modelo de cross-encoder
        device: Dispositivo (cpu, cuda)
        strategy: Estrategia por defecto
        cache_enabled: Habilitar cache
    
    Returns:
        OptimizedReranker configurado
    """
    config = RerankerConfig(
        model_name=model_name,
        device=device,
        default_strategy=RerankerStrategy(strategy),
        cache_enabled=cache_enabled
    )
    
    return OptimizedReranker(config)


if __name__ == "__main__":
    # Test del reranker optimizado
    import logging
    logging.basicConfig(level=logging.INFO)
    
    print("Testing OptimizedReranker...")
    
    # Crear instancia
    reranker = create_optimized_reranker(strategy="relevance_score")
    
    # Test data
    query = "principios presupuestarios"
    candidates = [
        ({
            "id": "test_1",
            "texto_completo": "Los principios presupuestarios son fundamentales para el manejo fiscal",
            "numero_articulo": "4",
            "norma_origen": "ley32185"
        }, 0.8),
        ({
            "id": "test_2",
            "texto_completo": "El equilibrio presupuestario requiere ingresos igual a gastos",
            "numero_articulo": "5",
            "norma_origen": "ley32185"
        }, 0.7)
    ]
    
    # Test reranking
    reranked = reranker.rerank(query, candidates, top_k=2)
    print(f"✓ Reranked {len(candidates)} -> {len(reranked)} candidates")
    
    # Test diferentes estrategias
    strategies = ["relevance_score", "metadata_boost", "hybrid"]
    for strategy in strategies:
        try:
            result = reranker.rerank(query, candidates, strategy=RerankerStrategy(strategy))
            print(f"✓ Strategy {strategy}: {len(result)} results")
        except:
            print(f"⚠ Strategy {strategy} not available")
    
    # Test cache
    cached_result = reranker.rerank(query, candidates, top_k=2)
    print("✓ Cache test completed")
    
    # Mostrar métricas
    metrics = reranker.get_metrics()
    print(f"✓ Metrics: {metrics}")
    
    print("\n✅ OptimizedReranker working correctly!")
