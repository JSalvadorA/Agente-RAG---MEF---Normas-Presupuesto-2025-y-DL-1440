"""
Embedding Manager Optimizado
Gestiona embeddings con cache y optimizaciones
"""

import logging
import time
import hashlib
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    import torch
    _HAVE_TRANSFORMERS = True
except ImportError:
    _HAVE_TRANSFORMERS = False

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingConfig:
    """Configuración del embedding manager"""
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    cache_embeddings: bool = True
    batch_size: int = 32
    max_length: int = 512
    normalize_embeddings: bool = True
    device: str = "auto"  # auto, cpu, cuda


class EmbeddingManager:
    """
    Gestor de embeddings optimizado con cache y batch processing
    """
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.model = None
        self.embedding_cache = {}
        self.cache_hits = 0
        self.total_requests = 0
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Inicializa el modelo de embeddings"""
        if not _HAVE_TRANSFORMERS:
            raise ImportError("sentence-transformers no está instalado")
        
        try:
            logger.info(f"Cargando modelo: {self.config.model_name}")
            self.model = SentenceTransformer(self.config.model_name)
            
            # Configurar dispositivo
            if self.config.device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self.config.device
            
            self.model = self.model.to(device)
            logger.info(f"Modelo cargado en: {device}")
            
        except Exception as e:
            logger.error(f"Error cargando modelo: {e}")
            raise
    
    def encode(self, texts: Union[str, List[str]], use_cache: bool = True) -> np.ndarray:
        """
        Genera embeddings para texto(s)
        
        Args:
            texts: Texto o lista de textos
            use_cache: Usar cache de embeddings
            
        Returns:
            Array de embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        self.total_requests += len(texts)
        
        if use_cache and self.config.cache_embeddings:
            return self._encode_with_cache(texts)
        else:
            return self._encode_direct(texts)
    
    def _encode_with_cache(self, texts: List[str]) -> np.ndarray:
        """Codifica con cache"""
        embeddings = []
        uncached_texts = []
        uncached_indices = []
        
        # Verificar cache
        for i, text in enumerate(texts):
            cache_key = self._get_cache_key(text)
            if cache_key in self.embedding_cache:
                embeddings.append(self.embedding_cache[cache_key])
                self.cache_hits += 1
            else:
                embeddings.append(None)
                uncached_texts.append(text)
                uncached_indices.append(i)
        
        # Generar embeddings para textos no cacheados
        if uncached_texts:
            new_embeddings = self._encode_direct(uncached_texts)
            
            # Guardar en cache y actualizar resultado
            for idx, embedding in zip(uncached_indices, new_embeddings):
                text = texts[idx]
                cache_key = self._get_cache_key(text)
                self.embedding_cache[cache_key] = embedding
                embeddings[idx] = embedding
        
        return np.array(embeddings)
    
    def _encode_direct(self, texts: List[str]) -> np.ndarray:
        """Codifica directamente sin cache"""
        try:
            # Procesar en batches
            all_embeddings = []
            for i in range(0, len(texts), self.config.batch_size):
                batch = texts[i:i + self.config.batch_size]
                
                # Generar embeddings
                batch_embeddings = self.model.encode(
                    batch,
                    batch_size=len(batch),
                    convert_to_numpy=True,
                    normalize_embeddings=self.config.normalize_embeddings,
                    show_progress_bar=False
                )
                
                all_embeddings.extend(batch_embeddings)
            
            return np.array(all_embeddings)
            
        except Exception as e:
            logger.error(f"Error generando embeddings: {e}")
            # Retornar embeddings cero como fallback
            dim = 384  # Dimensión por defecto para all-MiniLM-L6-v2
            return np.zeros((len(texts), dim))
    
    def _get_cache_key(self, text: str) -> str:
        """Genera clave de cache para texto"""
        # Normalizar texto
        normalized = text.strip().lower()[:self.config.max_length]
        
        # Hash del texto
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def get_embedding_dimension(self) -> int:
        """Obtiene dimensión de embeddings"""
        if self.model:
            return self.model.get_sentence_embedding_dimension()
        return 384  # Default para all-MiniLM-L6-v2
    
    def get_metrics(self) -> Dict[str, Any]:
        """Obtiene métricas del embedding manager"""
        cache_hit_rate = (
            self.cache_hits / self.total_requests 
            if self.total_requests > 0 else 0.0
        )
        
        return {
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": cache_hit_rate,
            "cache_size": len(self.embedding_cache),
            "model_name": self.config.model_name,
            "embedding_dimension": self.get_embedding_dimension()
        }
    
    def clear_cache(self):
        """Limpia cache de embeddings"""
        self.embedding_cache.clear()
        logger.info("Cache de embeddings limpiado")
    
    def optimize(self):
        """Optimiza el embedding manager"""
        # Limpiar cache si es muy grande
        if len(self.embedding_cache) > 10000:
            # Mantener solo los más recientes (esto es simplificado)
            keys_to_remove = list(self.embedding_cache.keys())[:-5000]
            for key in keys_to_remove:
                del self.embedding_cache[key]
            logger.info("Cache de embeddings optimizado")


def create_embedding_manager(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    cache_enabled: bool = True,
    batch_size: int = 32
) -> EmbeddingManager:
    """
    Factory function para crear EmbeddingManager
    
    Args:
        model_name: Nombre del modelo
        cache_enabled: Habilitar cache
        batch_size: Tamaño de batch
        
    Returns:
        EmbeddingManager configurado
    """
    config = EmbeddingConfig(
        model_name=model_name,
        cache_embeddings=cache_enabled,
        batch_size=batch_size
    )
    
    return EmbeddingManager(config)


if __name__ == "__main__":
    # Test básico
    print("Testing EmbeddingManager...")
    
    config = EmbeddingConfig(cache_embeddings=True)
    manager = EmbeddingManager(config)
    
    # Test encode
    texts = ["Este es un texto de prueba", "Otro texto diferente"]
    embeddings = manager.encode(texts)
    
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Dimension: {manager.get_embedding_dimension()}")
    
    # Test cache
    embeddings_cached = manager.encode(texts)
    assert np.array_equal(embeddings, embeddings_cached)
    
    metrics = manager.get_metrics()
    print(f"Metrics: {metrics}")
    
    print("EmbeddingManager working correctly!")
