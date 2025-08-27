"""
Cache Manager para el sistema RAG
Implementación local con DiskCache para reemplazar Redis
"""

import hashlib
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path

import diskcache
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CacheConfig:
    """Configuración del sistema de cache optimizada para RAG legal"""
    cache_dir: str = "./data/cache"
    max_size_mb: int = 200  # Optimizado para 528 segmentos
    ttl_hours: int = 24
    ttl_embeddings_hours: Optional[int] = None  # Embeddings permanentes
    ttl_queries_hours: int = 12  # Consultas legales más frecuentes
    ttl_chunks_hours: int = 48
    ttl_rerank_hours: int = 6   # Reranking results
    ttl_classification_hours: int = 24  # Query classification
    ttl_patterns_hours: int = 72  # Patrones legales más estables
    enable_stats: bool = True
    compression: bool = True
    legal_warmup: bool = True


@dataclass
class CacheStats:
    """Estadísticas del cache"""
    hits: int = 0
    misses: int = 0
    total_requests: int = 0
    cache_size_mb: float = 0.0
    num_keys: int = 0
    oldest_entry: Optional[datetime] = None
    newest_entry: Optional[datetime] = None
    
    @property
    def hit_rate(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return self.hits / self.total_requests


class CacheManager:
    """
    Gestor de cache multi-nivel para el sistema RAG.
    Maneja cache de consultas, embeddings, chunks y resultados.
    """
    
    def __init__(self, config: CacheConfig):
        self.config = config
        self.stats = CacheStats()
        
        # Crear directorio si no existe
        Path(config.cache_dir).mkdir(parents=True, exist_ok=True)
        
        # Inicializar cache con configuración
        self.cache = diskcache.Cache(
            directory=config.cache_dir,
            size_limit=config.max_size_mb * 1024 * 1024,  # Convertir MB a bytes
            disk_min_file_size=0 if config.compression else 2**20,
            statistics=config.enable_stats
        )
        
        # TTLs por tipo de dato (optimizados para dominio legal)
        self.ttls = {
            'query': timedelta(hours=config.ttl_queries_hours),
            'embedding': timedelta(hours=config.ttl_embeddings_hours) if config.ttl_embeddings_hours else None,
            'chunk': timedelta(hours=config.ttl_chunks_hours),
            'rerank': timedelta(hours=config.ttl_rerank_hours),
            'classification': timedelta(hours=config.ttl_classification_hours),
            'pattern': timedelta(hours=config.ttl_patterns_hours),
            'default': timedelta(hours=config.ttl_hours)
        }
        
        logger.info(f"Cache inicializado en {config.cache_dir}")
        self._update_stats()
    
    # ============= Métodos de Cache de Consultas =============
    
    def get_query_result(self, query: str, top_k: int, filters: Optional[Dict] = None) -> Optional[str]:
        """
        Obtiene el resultado cacheado de una consulta
        
        Args:
            query: Texto de la consulta
            top_k: Número de resultados solicitados
            filters: Filtros aplicados (norma, fecha, etc.)
        
        Returns:
            Resultado cacheado o None si no existe
        """
        key = self._make_query_key(query, top_k, filters)
        result = self._get_with_stats(key)
        
        if result is not None:
            logger.debug(f"Cache hit para consulta: {query[:50]}...")
        else:
            logger.debug(f"Cache miss para consulta: {query[:50]}...")
        
        return result
    
    def set_query_result(self, query: str, top_k: int, result: str, filters: Optional[Dict] = None):
        """
        Cachea el resultado de una consulta
        
        Args:
            query: Texto de la consulta
            top_k: Número de resultados solicitados
            result: Resultado a cachear
            filters: Filtros aplicados
        """
        key = self._make_query_key(query, top_k, filters)
        ttl = self.ttls['query']
        self._set_with_ttl(key, result, ttl)
        logger.debug(f"Resultado cacheado para: {query[:50]}...")
    
    # ============= Métodos de Cache de Embeddings =============
    
    def get_embedding(self, text: str, model_name: str) -> Optional[np.ndarray]:
        """
        Obtiene un embedding cacheado
        
        Args:
            text: Texto del que se generó el embedding
            model_name: Nombre del modelo usado
        
        Returns:
            Embedding como numpy array o None
        """
        key = self._make_embedding_key(text, model_name)
        result = self._get_with_stats(key)
        
        if result is not None:
            # Convertir de lista a numpy array
            return np.array(result)
        return None
    
    def set_embedding(self, text: str, model_name: str, embedding: np.ndarray):
        """
        Cachea un embedding
        
        Args:
            text: Texto del que se generó el embedding
            model_name: Nombre del modelo usado
            embedding: Vector de embedding
        """
        key = self._make_embedding_key(text, model_name)
        ttl = self.ttls['embedding']
        
        # Convertir numpy array a lista para serialización
        embedding_list = embedding.tolist()
        self._set_with_ttl(key, embedding_list, ttl)
    
    def get_batch_embeddings(self, texts: List[str], model_name: str) -> Tuple[Dict[int, np.ndarray], List[int]]:
        """
        Obtiene embeddings en batch del cache
        
        Args:
            texts: Lista de textos
            model_name: Nombre del modelo
        
        Returns:
            Tupla de (embeddings encontrados, índices faltantes)
        """
        found = {}
        missing = []
        
        for i, text in enumerate(texts):
            embedding = self.get_embedding(text, model_name)
            if embedding is not None:
                found[i] = embedding
            else:
                missing.append(i)
        
        logger.debug(f"Batch embeddings: {len(found)} encontrados, {len(missing)} faltantes")
        return found, missing
    
    def set_batch_embeddings(self, texts: List[str], model_name: str, embeddings: np.ndarray):
        """
        Cachea múltiples embeddings
        
        Args:
            texts: Lista de textos
            model_name: Nombre del modelo
            embeddings: Array de embeddings
        """
        for text, embedding in zip(texts, embeddings):
            self.set_embedding(text, model_name, embedding)
    
    # ============= Métodos de Cache de Chunks =============
    
    def get_retrieved_chunks(self, query_hash: str) -> Optional[List[Dict]]:
        """
        Obtiene chunks recuperados previamente para una consulta
        
        Args:
            query_hash: Hash de la consulta
        
        Returns:
            Lista de chunks o None
        """
        key = f"chunks_{query_hash}"
        return self._get_with_stats(key)
    
    def set_retrieved_chunks(self, query_hash: str, chunks: List[Dict]):
        """
        Cachea chunks recuperados
        
        Args:
            query_hash: Hash de la consulta
            chunks: Lista de chunks recuperados
        """
        key = f"chunks_{query_hash}"
        ttl = self.ttls['chunk']
        self._set_with_ttl(key, chunks, ttl)
    
    # ============= Métodos de Cache de Patrones =============
    
    def get_pattern_result(self, pattern_type: str, pattern_value: str) -> Optional[Any]:
        """
        Obtiene resultado cacheado para un patrón específico
        (ej: artículos específicos, disposiciones, etc.)
        
        Args:
            pattern_type: Tipo de patrón (article, disposition, etc.)
            pattern_value: Valor del patrón
        
        Returns:
            Resultado cacheado o None
        """
        key = f"pattern_{pattern_type}_{pattern_value}"
        return self._get_with_stats(key)
    
    def set_pattern_result(self, pattern_type: str, pattern_value: str, result: Any):
        """
        Cachea resultado de un patrón
        
        Args:
            pattern_type: Tipo de patrón
            pattern_value: Valor del patrón
            result: Resultado a cachear
        """
        key = f"pattern_{pattern_type}_{pattern_value}"
        # Los patrones tienen TTL más largo porque son más estables
        ttl = timedelta(hours=self.config.ttl_hours * 2)
        self._set_with_ttl(key, result, ttl)
    
    # ============= Métodos de Gestión del Cache =============
    
    def clear_expired(self):
        """Limpia entradas expiradas del cache"""
        before = len(self.cache)
        self.cache.expire()
        after = len(self.cache)
        logger.info(f"Limpiadas {before - after} entradas expiradas")
        self._update_stats()
    
    def clear_all(self):
        """Limpia todo el cache"""
        self.cache.clear()
        self.stats = CacheStats()
        logger.info("Cache completamente limpiado")
    
    def clear_by_type(self, cache_type: str):
        """
        Limpia entradas de un tipo específico
        
        Args:
            cache_type: Tipo de cache a limpiar (query, embedding, chunk, pattern)
        """
        prefix_map = {
            'query': 'query_',
            'embedding': 'emb_',
            'chunk': 'chunks_',
            'pattern': 'pattern_'
        }
        
        prefix = prefix_map.get(cache_type)
        if not prefix:
            logger.warning(f"Tipo de cache desconocido: {cache_type}")
            return
        
        count = 0
        for key in list(self.cache.iterkeys()):
            if key.startswith(prefix):
                del self.cache[key]
                count += 1
        
        logger.info(f"Limpiadas {count} entradas de tipo {cache_type}")
        self._update_stats()
    
    def optimize(self):
        """Optimiza el cache eliminando entradas menos usadas"""
        # Limpiar expirados primero
        self.clear_expired()
        
        # Si el cache está lleno, eliminar entradas menos recientes
        if self.get_size_mb() > self.config.max_size_mb * 0.9:
            logger.info("Cache cerca del límite, optimizando...")
            # DiskCache maneja esto automáticamente con su política LRU
            self.cache.cull()
        
        self._update_stats()
    
    def get_stats(self) -> Dict[str, Any]:
        """Obtiene estadísticas del cache"""
        self._update_stats()
        return asdict(self.stats)
    
    def get_size_mb(self) -> float:
        """Obtiene el tamaño actual del cache en MB"""
        return self.cache.volume() / (1024 * 1024)
    
    # ============= Métodos Privados =============
    
    def _make_query_key(self, query: str, top_k: int, filters: Optional[Dict] = None) -> str:
        """Genera una clave única para una consulta"""
        data = {
            'query': query.lower().strip(),
            'top_k': top_k,
            'filters': filters or {}
        }
        hash_str = json.dumps(data, sort_keys=True)
        return f"query_{hashlib.md5(hash_str.encode()).hexdigest()}"
    
    def _make_embedding_key(self, text: str, model_name: str) -> str:
        """Genera una clave única para un embedding"""
        data = f"{model_name}_{text}"
        return f"emb_{hashlib.md5(data.encode()).hexdigest()}"
    
    def _get_with_stats(self, key: str) -> Optional[Any]:
        """Obtiene un valor del cache y actualiza estadísticas"""
        value = self.cache.get(key, default=None)
        
        if self.config.enable_stats:
            self.stats.total_requests += 1
            if value is not None:
                self.stats.hits += 1
            else:
                self.stats.misses += 1
        
        return value
    
    def _set_with_ttl(self, key: str, value: Any, ttl: Optional[timedelta]):
        """Establece un valor en el cache con TTL opcional"""
        expire = ttl.total_seconds() if ttl else None
        self.cache.set(key, value, expire=expire)
    
    def _update_stats(self):
        """Actualiza las estadísticas del cache"""
        if not self.config.enable_stats:
            return
        
        self.stats.cache_size_mb = self.get_size_mb()
        self.stats.num_keys = len(self.cache)
        
        # Obtener fechas de entradas más antiguas y recientes
        if self.stats.num_keys > 0:
            # DiskCache no expone fácilmente las fechas, 
            # pero podemos aproximar con el tiempo actual
            self.stats.newest_entry = datetime.now()
    
    def warmup(self, common_queries: List[str] = None):
        """
        Precalienta el cache con consultas comunes
        
        Args:
            common_queries: Lista de consultas comunes para precalentar
        """
        if not common_queries:
            # Consultas comunes optimizadas para el dominio presupuestario 2025
            common_queries = [
                # Consultas específicas de LEY32185
                "presupuesto anual de gastos 2025",
                "gobierno central",
                "instancias descentralizadas",
                "gasto corriente",
                "gasto de capital",
                "servicio de la deuda",
                "gobiernos regionales",
                "gobiernos locales",
                "financiamiento",
                "pliegos presupuestarios",
                
                # Consultas específicas de DL1440
                "principios presupuestarios",
                "equilibrio presupuestario",
                "certificación del crédito presupuestario",
                "reserva de contingencia",
                "modificaciones presupuestarias",
                "DGPP",
                "MEF",
                "sistema nacional de presupuesto",
                "programación presupuestaria",
                "ejecución presupuestaria",
                
                # Consultas híbridas (ambas normas)
                "ley de presupuesto 2025",
                "DL 1440",
                "artículo 1",
                "artículo 2",
                "artículo 3",
                "presupuesto público",
                "recursos públicos",
                "anexos presupuestarios"
            ]
        
        logger.info(f"Precalentando cache con {len(common_queries)} consultas...")
        # Aquí normalmente ejecutarías las consultas para poblar el cache
        # Por ahora solo registramos la intención
        for query in common_queries:
            # Marcar como patrón común para TTL extendido
            self.set_pattern_result("common_query", query, True)
        
        logger.info("Cache precalentado")
    
    # ============= Métodos de Cache para Reranking =============
    
    def get_rerank_result(self, query: str, chunk_ids: List[str]) -> Optional[List[Tuple[str, float]]]:
        """
        Obtiene resultados de reranking cacheados
        
        Args:
            query: Consulta original
            chunk_ids: IDs de los chunks a rerangear
        
        Returns:
            Lista de tuplas (chunk_id, score) rerankeados o None
        """
        # Crear clave única basada en query + chunk_ids
        chunks_hash = hashlib.md5('_'.join(sorted(chunk_ids)).encode()).hexdigest()[:8]
        query_hash = hashlib.md5(query.lower().strip().encode()).hexdigest()[:8]
        key = f"rerank_{query_hash}_{chunks_hash}"
        
        result = self._get_with_stats(key)
        if result is not None:
            logger.debug(f"Cache hit para reranking: {query[:30]}...")
        return result
    
    def set_rerank_result(self, query: str, chunk_ids: List[str], ranked_results: List[Tuple[str, float]]):
        """
        Cachea resultados de reranking
        
        Args:
            query: Consulta original
            chunk_ids: IDs de los chunks rankeados
            ranked_results: Lista de tuplas (chunk_id, score)
        """
        chunks_hash = hashlib.md5('_'.join(sorted(chunk_ids)).encode()).hexdigest()[:8]
        query_hash = hashlib.md5(query.lower().strip().encode()).hexdigest()[:8]
        key = f"rerank_{query_hash}_{chunks_hash}"
        
        ttl = self.ttls['rerank']
        self._set_with_ttl(key, ranked_results, ttl)
        logger.debug(f"Resultados de reranking cacheados para: {query[:30]}...")
    
    # ============= Métodos de Cache para Clasificación =============
    
    def get_classification_result(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Obtiene resultado de clasificación de consulta cacheado
        
        Args:
            query: Texto de la consulta
        
        Returns:
            Resultado de clasificación o None
        """
        key = f"class_{hashlib.md5(query.lower().strip().encode()).hexdigest()}"
        result = self._get_with_stats(key)
        
        if result is not None:
            logger.debug(f"Cache hit para clasificación: {query[:30]}...")
        return result
    
    def set_classification_result(self, query: str, classification: Dict[str, Any]):
        """
        Cachea resultado de clasificación de consulta
        
        Args:
            query: Texto de la consulta
            classification: Resultado de clasificación
        """
        key = f"class_{hashlib.md5(query.lower().strip().encode()).hexdigest()}"
        ttl = self.ttls['classification']
        self._set_with_ttl(key, classification, ttl)
        logger.debug(f"Clasificación cacheada para: {query[:30]}...")
    
    # ============= Métodos de Cache para Artículos Específicos =============
    
    def get_article_cache(self, norma: str, article_num: str) -> Optional[Dict[str, Any]]:
        """
        Obtiene información cacheada de un artículo específico
        
        Args:
            norma: LEY32185 o DL1440
            article_num: Número del artículo
        
        Returns:
            Información del artículo o None
        """
        key = f"article_{norma}_{article_num}"
        return self._get_with_stats(key)
    
    def set_article_cache(self, norma: str, article_num: str, article_data: Dict[str, Any]):
        """
        Cachea información de un artículo específico
        
        Args:
            norma: LEY32185 o DL1440
            article_num: Número del artículo
            article_data: Información del artículo
        """
        key = f"article_{norma}_{article_num}"
        # Artículos específicos tienen TTL más largo
        ttl = self.ttls['pattern']
        self._set_with_ttl(key, article_data, ttl)
    
    # ============= Métodos de Cache Híbrido (BM25 + Vector) =============
    
    def get_hybrid_result(self, query: str, top_k: int, alpha: float = 0.5) -> Optional[List[Dict]]:
        """
        Obtiene resultado de búsqueda híbrida cacheado
        
        Args:
            query: Consulta
            top_k: Número de resultados
            alpha: Factor de combinación BM25/Vector
        
        Returns:
            Resultados híbridos o None
        """
        query_data = {
            'query': query.lower().strip(),
            'top_k': top_k,
            'alpha': alpha
        }
        key = f"hybrid_{hashlib.md5(json.dumps(query_data, sort_keys=True).encode()).hexdigest()}"
        return self._get_with_stats(key)
    
    def set_hybrid_result(self, query: str, top_k: int, results: List[Dict], alpha: float = 0.5):
        """
        Cachea resultado de búsqueda híbrida
        
        Args:
            query: Consulta
            top_k: Número de resultados
            results: Resultados híbridos
            alpha: Factor de combinación
        """
        query_data = {
            'query': query.lower().strip(),
            'top_k': top_k,
            'alpha': alpha
        }
        key = f"hybrid_{hashlib.md5(json.dumps(query_data, sort_keys=True).encode()).hexdigest()}"
        ttl = self.ttls['query']
        self._set_with_ttl(key, results, ttl)


# ============= Funciones de utilidad =============

def create_cache_manager(
    cache_dir: str = "./data/cache",
    max_size_mb: int = 200,  # Optimizado para 528 segmentos
    ttl_hours: int = 24,
    legal_optimized: bool = True
) -> CacheManager:
    """
    Factory function para crear un CacheManager optimizado para RAG legal
    
    Args:
        cache_dir: Directorio para el cache
        max_size_mb: Tamaño máximo en MB (200MB óptimo para dataset legal)
        ttl_hours: Tiempo de vida por defecto en horas
        legal_optimized: Si usar configuraciones optimizadas para dominio legal
    
    Returns:
        CacheManager configurado
    """
    if legal_optimized:
        config = CacheConfig(
            cache_dir=cache_dir,
            max_size_mb=max_size_mb,
            ttl_hours=ttl_hours,
            ttl_queries_hours=12,      # Consultas legales más frecuentes
            ttl_rerank_hours=6,        # Reranking temporal
            ttl_classification_hours=24,  # Clasificación estable
            ttl_patterns_hours=72,     # Patrones legales muy estables
            legal_warmup=True
        )
    else:
        config = CacheConfig(
            cache_dir=cache_dir,
            max_size_mb=max_size_mb,
            ttl_hours=ttl_hours
        )
    return CacheManager(config)


def benchmark_cache(cache_manager: CacheManager, num_operations: int = 1000):
    """
    Benchmark del sistema de cache
    
    Args:
        cache_manager: Instancia del CacheManager
        num_operations: Número de operaciones a probar
    """
    import random
    import string
    
    logger.info(f"Iniciando benchmark con {num_operations} operaciones...")
    
    # Generar datos de prueba
    test_queries = [
        ''.join(random.choices(string.ascii_letters + string.digits, k=50))
        for _ in range(num_operations // 10)
    ]
    
    # Test de escritura
    start_time = time.time()
    for i, query in enumerate(test_queries * 10):
        cache_manager.set_query_result(query, 10, f"Result_{i}")
    write_time = time.time() - start_time
    
    # Test de lectura (con hits)
    start_time = time.time()
    hits = 0
    for query in test_queries * 10:
        result = cache_manager.get_query_result(query, 10)
        if result:
            hits += 1
    read_hit_time = time.time() - start_time
    
    # Test de lectura (con misses)
    start_time = time.time()
    misses = 0
    for _ in range(num_operations):
        query = ''.join(random.choices(string.ascii_letters, k=50))
        result = cache_manager.get_query_result(query, 10)
        if not result:
            misses += 1
    read_miss_time = time.time() - start_time
    
    # Resultados
    stats = cache_manager.get_stats()
    
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)
    print(f"Operaciones totales: {num_operations}")
    print(f"Tiempo de escritura: {write_time:.3f}s ({num_operations/write_time:.0f} ops/s)")
    print(f"Tiempo de lectura (hits): {read_hit_time:.3f}s ({num_operations/read_hit_time:.0f} ops/s)")
    print(f"Tiempo de lectura (misses): {read_miss_time:.3f}s ({num_operations/read_miss_time:.0f} ops/s)")
    print(f"Hit rate: {stats['hit_rate']:.2%}")
    print(f"Tamaño del cache: {stats['cache_size_mb']:.2f} MB")
    print(f"Número de claves: {stats['num_keys']}")
    print("="*60)


if __name__ == "__main__":
    # Test del cache manager
    logging.basicConfig(level=logging.INFO)
    
    # Crear instancia
    cache = create_cache_manager()
    
    # Test básico
    print("Testing cache operations...")
    
    # Test de consulta
    cache.set_query_result("test query", 5, "test result")
    result = cache.get_query_result("test query", 5)
    assert result == "test result", "Query cache failed"
    print("✓ Query cache working")
    
    # Test de embedding
    test_embedding = np.random.rand(384)
    cache.set_embedding("test text", "test_model", test_embedding)
    retrieved = cache.get_embedding("test text", "test_model")
    assert np.allclose(test_embedding, retrieved), "Embedding cache failed"
    print("✓ Embedding cache working")
    
    # Test de chunks
    test_chunks = [{"id": 1, "text": "chunk1"}, {"id": 2, "text": "chunk2"}]
    cache.set_retrieved_chunks("query_hash_123", test_chunks)
    retrieved_chunks = cache.get_retrieved_chunks("query_hash_123")
    assert retrieved_chunks == test_chunks, "Chunk cache failed"
    print("✓ Chunk cache working")
    
    # Mostrar estadísticas
    stats = cache.get_stats()
    print(f"\nCache stats: {stats}")
    
    # Ejecutar benchmark
    benchmark_cache(cache, num_operations=100)
    
    print("\n✅ All tests passed!")