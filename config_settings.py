"""
Sistema de Configuración Unificado para RAG v2.0
Configuraciones centralizadas y validación automática
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum
from pathlib import Path

# Cargar variables de entorno desde .env
try:
    from dotenv import load_dotenv
    load_dotenv()  # Carga automáticamente el archivo .env
except ImportError:
    # Si python-dotenv no está instalado, continuar sin error
    pass


class StorageBackend(Enum):
    """Tipos de backend de almacenamiento"""
    LOCAL = "local"
    DOCKER = "docker" 
    HYBRID = "hybrid"


class LogLevel(Enum):
    """Niveles de logging"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass
class ModelConfig:
    """Configuración de modelos ML"""
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    gemini_model: str = "gemini-1.5-flash"
    gemini_api_key: str = ""
    use_gpu: bool = False
    batch_size: int = 32
    max_sequence_length: int = 512


@dataclass
class CacheConfig:
    """Configuración del sistema de cache"""
    cache_dir: str = "./data/cache"
    max_size_mb: int = 200
    ttl_hours: int = 24
    ttl_embeddings_hours: Optional[int] = None
    ttl_queries_hours: int = 12
    ttl_rerank_hours: int = 6
    enable_stats: bool = True
    compression: bool = True
    warmup_enabled: bool = True


@dataclass
class VectorStoreConfig:
    """Configuración del vector store"""
    index_path: str = "./data/faiss_index"
    index_type: str = "IVF"  # IVF, Flat, HNSW
    nlist: int = 50
    nprobe: int = 8
    dimension: int = 384
    normalize: bool = True
    enable_filters: bool = True


@dataclass
class SearchConfig:
    """Configuración de búsqueda"""
    top_k_retrieval: int = 20
    top_k_rerank: int = 5
    use_reranker: bool = True
    hybrid_alpha: float = 0.5  # Balance BM25 vs Vector
    rrf_k: int = 60  # Reciprocal Rank Fusion parameter


@dataclass
class PerformanceConfig:
    """Configuración de rendimiento"""
    max_workers: int = 4
    timeout_seconds: int = 30
    memory_limit_mb: int = 2048
    enable_profiling: bool = False
    enable_monitoring: bool = True


@dataclass
class DatabaseConfig:
    """Configuración de base de datos"""
    db_path: str = "./data/rag_metadata.db"
    backup_enabled: bool = True
    backup_interval_hours: int = 24
    cleanup_days: int = 30
    wal_mode: bool = True


@dataclass
class SecurityConfig:
    """Configuración de seguridad"""
    enable_rate_limiting: bool = True
    max_requests_per_minute: int = 60
    enable_query_sanitization: bool = True
    log_queries: bool = True
    max_query_length: int = 1000


@dataclass
class UIConfig:
    """Configuración de interfaz de usuario"""
    streamlit_port: int = 8501
    enable_debug_mode: bool = False
    show_confidence_scores: bool = True
    max_history_items: int = 100
    enable_export: bool = True


@dataclass
class RAGConfig:
    """Configuración unificada del sistema RAG v2.0"""
    
    # Configuraciones principales
    storage_backend: StorageBackend = StorageBackend.LOCAL
    data_path: str = "./data"
    log_level: LogLevel = LogLevel.INFO
    enable_debug: bool = False
    
    # Paths de datos
    ley_jsonl_path: str = "./optimized_default/optimized_salida_ley32185_.jsonl"
    dl_jsonl_path: str = "./optimized_default/optimized_salida_dl1440_.jsonl"
    
    # Configuraciones de componentes
    models: ModelConfig = field(default_factory=ModelConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    
    def __post_init__(self):
        """Validaciones post-inicialización"""
        self.validate()
    
    def validate(self):
        """Valida la configuración"""
        errors = []
        
        # Validar paths
        if not os.path.exists(self.ley_jsonl_path):
            errors.append(f"LEY JSONL no encontrado: {self.ley_jsonl_path}")
        if not os.path.exists(self.dl_jsonl_path):
            errors.append(f"DL JSONL no encontrado: {self.dl_jsonl_path}")
        
        # Validar API key de Gemini si está configurado
        if not self.models.gemini_api_key and not os.getenv("GEMINI_API_KEY"):
            errors.append("GEMINI_API_KEY no configurado")
        
        # Validar configuración de cache
        if self.cache.max_size_mb < 50:
            errors.append("Tamaño de cache muy pequeño (mín 50MB)")
        
        # Validar configuración de búsqueda
        if self.search.top_k_retrieval < self.search.top_k_rerank:
            errors.append("top_k_retrieval debe ser >= top_k_rerank")
        
        if errors:
            raise ValueError(f"Errores de configuración: {errors}")
    
    @classmethod
    def from_env(cls) -> 'RAGConfig':
        """Crea configuración desde variables de entorno"""
        config = cls()
        
        # Cargar configuraciones desde env
        config.models.gemini_api_key = os.getenv("GEMINI_API_KEY", "")
        config.models.embedding_model = os.getenv("EMBEDDING_MODEL", config.models.embedding_model)
        config.data_path = os.getenv("RAG_DATA_PATH", config.data_path)
        config.cache.cache_dir = os.getenv("RAG_CACHE_DIR", config.cache.cache_dir)
        
        # Configuraciones booleanas
        config.enable_debug = os.getenv("RAG_DEBUG", "false").lower() == "true"
        config.models.use_gpu = os.getenv("USE_GPU", "false").lower() == "true"
        config.cache.enable_stats = os.getenv("CACHE_STATS", "true").lower() == "true"
        
        # Configuraciones numéricas
        try:
            config.cache.max_size_mb = int(os.getenv("CACHE_SIZE_MB", str(config.cache.max_size_mb)))
            config.search.top_k_retrieval = int(os.getenv("TOP_K_RETRIEVAL", str(config.search.top_k_retrieval)))
            config.performance.max_workers = int(os.getenv("MAX_WORKERS", str(config.performance.max_workers)))
        except ValueError as e:
            raise ValueError(f"Error en configuración numérica desde env: {e}")
        
        return config
    
    @classmethod
    def from_file(cls, config_path: str) -> 'RAGConfig':
        """Carga configuración desde archivo JSON"""
        import json
        
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Archivo de configuración no encontrado: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'RAGConfig':
        """Crea configuración desde diccionario"""
        # Separar configuraciones por componentes
        models_config = config_dict.pop('models', {})
        cache_config = config_dict.pop('cache', {})
        vector_store_config = config_dict.pop('vector_store', {})
        search_config = config_dict.pop('search', {})
        performance_config = config_dict.pop('performance', {})
        database_config = config_dict.pop('database', {})
        security_config = config_dict.pop('security', {})
        ui_config = config_dict.pop('ui', {})
        
        # Crear configuraciones de componentes
        models = ModelConfig(**models_config)
        cache = CacheConfig(**cache_config)
        vector_store = VectorStoreConfig(**vector_store_config)
        search = SearchConfig(**search_config)
        performance = PerformanceConfig(**performance_config)
        database = DatabaseConfig(**database_config)
        security = SecurityConfig(**security_config)
        ui = UIConfig(**ui_config)
        
        # Convertir enums
        if 'storage_backend' in config_dict:
            config_dict['storage_backend'] = StorageBackend(config_dict['storage_backend'])
        if 'log_level' in config_dict:
            config_dict['log_level'] = LogLevel(config_dict['log_level'])
        
        return cls(
            models=models,
            cache=cache,
            vector_store=vector_store,
            search=search,
            performance=performance,
            database=database,
            security=security,
            ui=ui,
            **config_dict
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convierte configuración a diccionario"""
        from dataclasses import asdict
        result = asdict(self)
        
        # Convertir enums a strings
        result['storage_backend'] = self.storage_backend.value
        result['log_level'] = self.log_level.value
        
        return result
    
    def save_to_file(self, config_path: str):
        """Guarda configuración a archivo JSON"""
        import json
        
        # Crear directorio si no existe
        Path(config_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    def get_summary(self) -> Dict[str, Any]:
        """Obtiene resumen de configuración para logging"""
        return {
            "storage_backend": self.storage_backend.value,
            "embedding_model": self.models.embedding_model,
            "use_gpu": self.models.use_gpu,
            "cache_size_mb": self.cache.max_size_mb,
            "top_k_retrieval": self.search.top_k_retrieval,
            "enable_debug": self.enable_debug,
            "data_path": self.data_path
        }


# ============= Funciones de utilidad =============

def create_default_config() -> RAGConfig:
    """Crea configuración por defecto optimizada para sistema local"""
    config = RAGConfig()
    
    # Optimizaciones para sistema local sin GPU
    config.models.use_gpu = False
    config.models.batch_size = 32
    config.cache.max_size_mb = 200
    config.vector_store.index_type = "IVF"
    config.performance.max_workers = 4
    
    return config


def create_production_config() -> RAGConfig:
    """Crea configuración optimizada para producción"""
    config = create_default_config()
    
    # Optimizaciones para producción
    config.cache.max_size_mb = 500
    config.cache.warmup_enabled = True
    config.performance.enable_monitoring = True
    config.database.backup_enabled = True
    config.security.enable_rate_limiting = True
    config.log_level = LogLevel.INFO
    
    return config


def create_development_config() -> RAGConfig:
    """Crea configuración para desarrollo"""
    config = create_default_config()
    
    # Optimizaciones para desarrollo
    config.enable_debug = True
    config.log_level = LogLevel.DEBUG
    config.ui.enable_debug_mode = True
    config.performance.enable_profiling = True
    config.cache.max_size_mb = 100
    
    return config


if __name__ == "__main__":
    # Test de configuraciones
    print("Testing configurations...")
    
    # Test configuración por defecto
    config = create_default_config()
    print(f"✓ Default config: {config.get_summary()}")
    
    # Test configuración desde env
    try:
        env_config = RAGConfig.from_env()
        print(f"✓ Env config: {env_config.get_summary()}")
    except Exception as e:
        print(f"⚠ Env config error (expected): {e}")
    
    # Test serialización
    config_dict = config.to_dict()
    restored_config = RAGConfig.from_dict(config_dict)
    assert restored_config.models.embedding_model == config.models.embedding_model
    print("✓ Serialization working")
    
    print("\n✅ Configuration system working!")