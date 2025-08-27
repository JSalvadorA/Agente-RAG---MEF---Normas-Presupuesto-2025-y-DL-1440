"""
Session Manager v2.0
Sistema de gestión de sesiones de usuario con historial persistente
"""

import os
import json
import time
import uuid
import logging
import threading
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import datetime, timedelta
from enum import Enum

logger = logging.getLogger(__name__)


class SessionStatus(Enum):
    """Estados de sesión"""
    ACTIVE = "active"
    INACTIVE = "inactive"
    EXPIRED = "expired"
    TERMINATED = "terminated"


class QueryType(Enum):
    """Tipos de consulta para análisis"""
    QUESTION = "question"
    FOLLOWUP = "followup"
    CLARIFICATION = "clarification"
    NEW_TOPIC = "new_topic"


@dataclass
class QueryEntry:
    """Entrada de consulta en el historial"""
    query_id: str
    query_text: str
    response_text: str
    timestamp: datetime
    query_type: QueryType = QueryType.QUESTION
    processing_time_ms: float = 0.0
    confidence_score: float = 0.0
    norms_used: List[str] = field(default_factory=list)
    documents_retrieved: int = 0
    user_feedback: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionContext:
    """Contexto de conversación de la sesión"""
    current_topic: Optional[str] = None
    discussed_topics: List[str] = field(default_factory=list)
    mentioned_norms: List[str] = field(default_factory=list)
    mentioned_articles: List[str] = field(default_factory=list)
    user_preferences: Dict[str, Any] = field(default_factory=dict)
    conversation_flow: List[str] = field(default_factory=list)


@dataclass
class SessionConfig:
    """Configuración para gestión de sesiones"""
    # Persistencia
    sessions_dir: str = "./data/sessions"
    auto_save_enabled: bool = True
    auto_save_interval_seconds: int = 60
    
    # Expiración
    session_timeout_minutes: int = 120
    inactive_cleanup_hours: int = 24
    max_history_entries: int = 100
    
    # Contexto
    enable_context_tracking: bool = True
    max_context_topics: int = 10
    context_relevance_threshold: float = 0.6
    
    # Optimizaciones
    enable_compression: bool = True
    enable_analytics: bool = True
    cache_active_sessions: bool = True


@dataclass
class SessionMetrics:
    """Métricas de la sesión"""
    total_queries: int = 0
    avg_response_time_ms: float = 0.0
    avg_confidence_score: float = 0.0
    most_used_norms: Dict[str, int] = field(default_factory=dict)
    query_type_distribution: Dict[QueryType, int] = field(default_factory=dict)
    session_duration_minutes: float = 0.0
    user_satisfaction_score: Optional[float] = None


class UserSession:
    """
    Representa una sesión individual de usuario con historial y contexto
    """
    
    def __init__(self, session_id: str, user_id: str = None, config: SessionConfig = None):
        self.session_id = session_id
        self.user_id = user_id or "anonymous"
        self.config = config or SessionConfig()
        
        # Estado de la sesión
        self.status = SessionStatus.ACTIVE
        self.created_at = datetime.now()
        self.last_activity = datetime.now()
        self.expires_at = datetime.now() + timedelta(minutes=self.config.session_timeout_minutes)
        
        # Historial y contexto
        self.query_history: List[QueryEntry] = []
        self.context = SessionContext()
        self.metrics = SessionMetrics()
        
        # Control de concurrencia
        self._lock = threading.RLock()
        
        # Cargar sesión existente si existe
        self._load_session()
    
    def add_query(self, query_text: str, response_text: str,
                  processing_time_ms: float = 0.0,
                  confidence_score: float = 0.0,
                  norms_used: List[str] = None,
                  documents_retrieved: int = 0,
                  metadata: Dict[str, Any] = None) -> str:
        """
        Agrega una nueva consulta al historial
        
        Returns:
            ID de la consulta agregada
        """
        with self._lock:
            query_id = str(uuid.uuid4())
            
            # Determinar tipo de consulta
            query_type = self._classify_query_type(query_text)
            
            # Crear entrada
            entry = QueryEntry(
                query_id=query_id,
                query_text=query_text,
                response_text=response_text,
                timestamp=datetime.now(),
                query_type=query_type,
                processing_time_ms=processing_time_ms,
                confidence_score=confidence_score,
                norms_used=norms_used or [],
                documents_retrieved=documents_retrieved,
                metadata=metadata or {}
            )
            
            # Agregar al historial
            self.query_history.append(entry)
            
            # Mantener límite de historial
            if len(self.query_history) > self.config.max_history_entries:
                self.query_history = self.query_history[-self.config.max_history_entries:]
            
            # Actualizar contexto
            if self.config.enable_context_tracking:
                self._update_context(entry)
            
            # Actualizar métricas
            self._update_metrics(entry)
            
            # Actualizar actividad
            self._update_activity()
            
            # Auto-guardar si está habilitado
            if self.config.auto_save_enabled:
                self._save_session()
            
            logger.debug(f"Consulta agregada a sesión {self.session_id}: {query_id}")
            return query_id
    
    def _classify_query_type(self, query_text: str) -> QueryType:
        """Clasifica el tipo de consulta basado en el contexto"""
        query_lower = query_text.lower()
        
        # Indicadores de seguimiento
        followup_indicators = [
            "también", "además", "y qué", "y cómo", "entonces",
            "pero", "sin embargo", "ahora", "luego"
        ]
        
        # Indicadores de clarificación
        clarification_indicators = [
            "qué significa", "puedes explicar", "no entiendo",
            "clarifica", "especifica", "detalla", "amplía"
        ]
        
        # Verificar si hay historial previo
        if not self.query_history:
            return QueryType.QUESTION
        
        last_query = self.query_history[-1]
        time_since_last = (datetime.now() - last_query.timestamp).total_seconds()
        
        # Si ha pasado mucho tiempo, probablemente es un tema nuevo
        if time_since_last > 600:  # 10 minutos
            return QueryType.NEW_TOPIC
        
        # Verificar indicadores específicos
        if any(indicator in query_lower for indicator in clarification_indicators):
            return QueryType.CLARIFICATION
        
        if any(indicator in query_lower for indicator in followup_indicators):
            return QueryType.FOLLOWUP
        
        # Verificar continuidad temática
        if self._is_topic_continuation(query_text):
            return QueryType.FOLLOWUP
        
        return QueryType.NEW_TOPIC
    
    def _is_topic_continuation(self, query_text: str) -> bool:
        """Verifica si la consulta continúa el tema actual"""
        if not self.query_history or not self.context.current_topic:
            return False
        
        query_words = set(query_text.lower().split())
        topic_words = set(self.context.current_topic.lower().split())
        
        # Verificar overlap de palabras
        overlap = len(query_words & topic_words)
        return overlap >= 2 or len(query_words & topic_words) / len(query_words | topic_words) > 0.3
    
    def _update_context(self, entry: QueryEntry):
        """Actualiza el contexto de la conversación"""
        query_text = entry.query_text.lower()
        
        # Extraer temas potenciales (palabras clave importantes)
        potential_topics = self._extract_topics(query_text)
        
        # Actualizar tema actual
        if potential_topics:
            self.context.current_topic = potential_topics[0]
        
        # Agregar a temas discutidos
        for topic in potential_topics:
            if topic not in self.context.discussed_topics:
                self.context.discussed_topics.append(topic)
        
        # Mantener límite de temas
        if len(self.context.discussed_topics) > self.config.max_context_topics:
            self.context.discussed_topics = self.context.discussed_topics[-self.config.max_context_topics:]
        
        # Actualizar normas mencionadas
        if entry.norms_used:
            for norm in entry.norms_used:
                if norm not in self.context.mentioned_norms:
                    self.context.mentioned_norms.append(norm)
        
        # Extraer números de artículos mencionados
        import re
        articles = re.findall(r'\bart(?:ículo)?\.?\s*(\d+)\b', query_text)
        for article in articles:
            if article not in self.context.mentioned_articles:
                self.context.mentioned_articles.append(article)
        
        # Agregar al flujo de conversación
        self.context.conversation_flow.append(entry.query_type.value)
        if len(self.context.conversation_flow) > 20:  # Mantener últimos 20
            self.context.conversation_flow = self.context.conversation_flow[-20:]
    
    def _extract_topics(self, text: str) -> List[str]:
        """Extrae temas/palabras clave importantes del texto"""
        import re
        
        # Palabras clave importantes en el dominio
        important_terms = [
            "presupuesto", "equilibrio", "principios", "fiscal",
            "certificación", "modificaciones", "crédito",
            "ingresos", "gastos", "mef", "dgpp", "normas",
            "artículo", "ley", "decreto", "procedimiento"
        ]
        
        text_words = set(re.findall(r'\b\w+\b', text.lower()))
        found_topics = []
        
        for term in important_terms:
            if term in text_words:
                found_topics.append(term)
        
        # También buscar frases de 2-3 palabras
        phrases = re.findall(r'\b(?:\w+\s+){1,2}\w+\b', text)
        for phrase in phrases:
            if len(phrase.split()) >= 2 and any(word in important_terms for word in phrase.split()):
                found_topics.append(phrase.strip())
        
        return found_topics[:5]  # Máximo 5 temas
    
    def _update_metrics(self, entry: QueryEntry):
        """Actualiza métricas de la sesión"""
        self.metrics.total_queries += 1
        
        # Actualizar tiempo promedio de respuesta
        n = self.metrics.total_queries
        avg_time = self.metrics.avg_response_time_ms
        self.metrics.avg_response_time_ms = (
            (avg_time * (n - 1) + entry.processing_time_ms) / n
        )
        
        # Actualizar confianza promedio
        avg_conf = self.metrics.avg_confidence_score
        self.metrics.avg_confidence_score = (
            (avg_conf * (n - 1) + entry.confidence_score) / n
        )
        
        # Actualizar normas más usadas
        for norm in entry.norms_used:
            self.metrics.most_used_norms[norm] = self.metrics.most_used_norms.get(norm, 0) + 1
        
        # Actualizar distribución de tipos de consulta
        query_type = entry.query_type
        self.metrics.query_type_distribution[query_type] = (
            self.metrics.query_type_distribution.get(query_type, 0) + 1
        )
        
        # Actualizar duración de sesión
        duration = (datetime.now() - self.created_at).total_seconds() / 60
        self.metrics.session_duration_minutes = duration
    
    def _update_activity(self):
        """Actualiza marcadores de actividad"""
        self.last_activity = datetime.now()
        self.expires_at = datetime.now() + timedelta(minutes=self.config.session_timeout_minutes)
        
        if self.status == SessionStatus.INACTIVE:
            self.status = SessionStatus.ACTIVE
    
    def add_feedback(self, query_id: str, feedback: str):
        """Agrega feedback del usuario a una consulta específica"""
        with self._lock:
            for entry in self.query_history:
                if entry.query_id == query_id:
                    entry.user_feedback = feedback
                    
                    # Actualizar satisfacción si es numérica
                    try:
                        if feedback.isdigit():
                            score = float(feedback)
                            if 1 <= score <= 5:
                                # Calcular promedio de satisfacción
                                if self.metrics.user_satisfaction_score is None:
                                    self.metrics.user_satisfaction_score = score
                                else:
                                    current = self.metrics.user_satisfaction_score
                                    self.metrics.user_satisfaction_score = (current + score) / 2
                    except:
                        pass
                    
                    break
            
            if self.config.auto_save_enabled:
                self._save_session()
    
    def get_context_summary(self) -> str:
        """Obtiene resumen del contexto actual"""
        if not self.context.current_topic:
            return "Sin contexto previo"
        
        summary_parts = [f"Tema actual: {self.context.current_topic}"]
        
        if self.context.mentioned_norms:
            norms_str = ", ".join(self.context.mentioned_norms[-3:])  # Últimas 3
            summary_parts.append(f"Normas mencionadas: {norms_str}")
        
        if self.context.mentioned_articles:
            articles_str = ", ".join(self.context.mentioned_articles[-3:])  # Últimos 3
            summary_parts.append(f"Artículos mencionados: {articles_str}")
        
        return " | ".join(summary_parts)
    
    def get_related_queries(self, current_query: str, limit: int = 3) -> List[QueryEntry]:
        """Obtiene consultas relacionadas del historial"""
        if not self.query_history:
            return []
        
        current_words = set(current_query.lower().split())
        scored_queries = []
        
        for entry in self.query_history[-10:]:  # Solo últimas 10
            query_words = set(entry.query_text.lower().split())
            
            # Calcular similitud simple basada en overlap de palabras
            overlap = len(current_words & query_words)
            total = len(current_words | query_words)
            similarity = overlap / total if total > 0 else 0
            
            if similarity > 0.2:  # Umbral mínimo
                scored_queries.append((entry, similarity))
        
        # Ordenar por similitud y retornar top N
        scored_queries.sort(key=lambda x: x[1], reverse=True)
        return [entry for entry, score in scored_queries[:limit]]
    
    def is_expired(self) -> bool:
        """Verifica si la sesión ha expirado"""
        return datetime.now() > self.expires_at
    
    def is_active(self) -> bool:
        """Verifica si la sesión está activa"""
        return self.status == SessionStatus.ACTIVE and not self.is_expired()
    
    def terminate(self):
        """Termina la sesión"""
        with self._lock:
            self.status = SessionStatus.TERMINATED
            self._save_session()
    
    def _save_session(self):
        """Guarda la sesión en disco"""
        try:
            sessions_dir = Path(self.config.sessions_dir)
            sessions_dir.mkdir(parents=True, exist_ok=True)
            
            session_file = sessions_dir / f"{self.session_id}.json"
            
            # Convertir a formato serializable
            session_data = {
                "session_id": self.session_id,
                "user_id": self.user_id,
                "status": self.status.value,
                "created_at": self.created_at.isoformat(),
                "last_activity": self.last_activity.isoformat(),
                "expires_at": self.expires_at.isoformat(),
                "query_history": [
                    {
                        **asdict(entry),
                        "timestamp": entry.timestamp.isoformat(),
                        "query_type": entry.query_type.value
                    }
                    for entry in self.query_history
                ],
                "context": asdict(self.context),
                "metrics": {
                    **asdict(self.metrics),
                    "query_type_distribution": {
                        qt.value: count 
                        for qt, count in self.metrics.query_type_distribution.items()
                    }
                }
            }
            
            with open(session_file, 'w', encoding='utf-8') as f:
                json.dump(session_data, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            logger.error(f"Error guardando sesión {self.session_id}: {e}")
    
    def _load_session(self):
        """Carga la sesión desde disco si existe"""
        try:
            session_file = Path(self.config.sessions_dir) / f"{self.session_id}.json"
            
            if not session_file.exists():
                return
            
            with open(session_file, 'r', encoding='utf-8') as f:
                session_data = json.load(f)
            
            # Restaurar datos básicos
            self.user_id = session_data.get("user_id", self.user_id)
            self.status = SessionStatus(session_data.get("status", "active"))
            self.created_at = datetime.fromisoformat(session_data["created_at"])
            self.last_activity = datetime.fromisoformat(session_data["last_activity"])
            self.expires_at = datetime.fromisoformat(session_data["expires_at"])
            
            # Restaurar historial
            self.query_history = []
            for entry_data in session_data.get("query_history", []):
                entry = QueryEntry(
                    query_id=entry_data["query_id"],
                    query_text=entry_data["query_text"],
                    response_text=entry_data["response_text"],
                    timestamp=datetime.fromisoformat(entry_data["timestamp"]),
                    query_type=QueryType(entry_data["query_type"]),
                    processing_time_ms=entry_data.get("processing_time_ms", 0.0),
                    confidence_score=entry_data.get("confidence_score", 0.0),
                    norms_used=entry_data.get("norms_used", []),
                    documents_retrieved=entry_data.get("documents_retrieved", 0),
                    user_feedback=entry_data.get("user_feedback"),
                    metadata=entry_data.get("metadata", {})
                )
                self.query_history.append(entry)
            
            # Restaurar contexto
            context_data = session_data.get("context", {})
            self.context = SessionContext(**context_data)
            
            # Restaurar métricas
            metrics_data = session_data.get("metrics", {})
            
            # Convertir distribución de tipos de consulta
            qt_dist = metrics_data.get("query_type_distribution", {})
            qt_dist_converted = {
                QueryType(qt): count for qt, count in qt_dist.items()
            }
            metrics_data["query_type_distribution"] = qt_dist_converted
            
            self.metrics = SessionMetrics(**metrics_data)
            
            logger.debug(f"Sesión {self.session_id} cargada desde disco")
            
        except Exception as e:
            logger.warning(f"Error cargando sesión {self.session_id}: {e}")


class SessionManager:
    """
    Gestor principal de sesiones de usuario
    """
    
    def __init__(self, config: SessionConfig = None):
        self.config = config or SessionConfig()
        self._active_sessions: Dict[str, UserSession] = {}
        self._session_lock = threading.RLock()
        
        # Thread para limpieza automática
        self._cleanup_thread = None
        self._stop_cleanup = threading.Event()
        
        # Inicializar
        self._initialize()
    
    def _initialize(self):
        """Inicializa el gestor de sesiones"""
        # Crear directorio de sesiones
        Path(self.config.sessions_dir).mkdir(parents=True, exist_ok=True)
        
        # Cargar sesiones activas desde disco
        if self.config.cache_active_sessions:
            self._load_active_sessions()
        
        # Iniciar thread de limpieza
        self._start_cleanup_thread()
        
        logger.info("SessionManager inicializado")
    
    def create_session(self, user_id: str = None) -> str:
        """
        Crea una nueva sesión
        
        Returns:
            ID de la sesión creada
        """
        session_id = str(uuid.uuid4())
        
        with self._session_lock:
            session = UserSession(session_id, user_id, self.config)
            self._active_sessions[session_id] = session
        
        logger.info(f"Nueva sesión creada: {session_id} para usuario {user_id}")
        return session_id
    
    def get_session(self, session_id: str) -> Optional[UserSession]:
        """Obtiene una sesión por ID"""
        with self._session_lock:
            session = self._active_sessions.get(session_id)
            
            if session and session.is_expired():
                session.status = SessionStatus.EXPIRED
                return None
            
            return session
    
    def add_query_to_session(self, session_id: str, query_text: str, 
                           response_text: str, **kwargs) -> Optional[str]:
        """Agrega una consulta a la sesión especificada"""
        session = self.get_session(session_id)
        if not session:
            return None
        
        return session.add_query(query_text, response_text, **kwargs)
    
    def add_feedback_to_session(self, session_id: str, query_id: str, feedback: str):
        """Agrega feedback a una consulta específica"""
        session = self.get_session(session_id)
        if session:
            session.add_feedback(query_id, feedback)
    
    def get_session_context(self, session_id: str) -> Optional[str]:
        """Obtiene resumen del contexto de la sesión"""
        session = self.get_session(session_id)
        return session.get_context_summary() if session else None
    
    def get_related_queries(self, session_id: str, current_query: str, 
                          limit: int = 3) -> List[QueryEntry]:
        """Obtiene consultas relacionadas de la sesión"""
        session = self.get_session(session_id)
        return session.get_related_queries(current_query, limit) if session else []
    
    def terminate_session(self, session_id: str):
        """Termina una sesión"""
        with self._session_lock:
            session = self._active_sessions.get(session_id)
            if session:
                session.terminate()
                del self._active_sessions[session_id]
        
        logger.info(f"Sesión {session_id} terminada")
    
    def get_user_sessions(self, user_id: str) -> List[str]:
        """Obtiene todas las sesiones activas de un usuario"""
        with self._session_lock:
            return [
                session_id for session_id, session in self._active_sessions.items()
                if session.user_id == user_id and session.is_active()
            ]
    
    def get_session_stats(self) -> Dict[str, Any]:
        """Obtiene estadísticas del gestor de sesiones"""
        with self._session_lock:
            active_sessions = sum(1 for s in self._active_sessions.values() if s.is_active())
            expired_sessions = sum(1 for s in self._active_sessions.values() if s.is_expired())
            
            total_queries = sum(s.metrics.total_queries for s in self._active_sessions.values())
            avg_session_duration = sum(
                s.metrics.session_duration_minutes for s in self._active_sessions.values()
            ) / len(self._active_sessions) if self._active_sessions else 0
            
            return {
                "total_sessions": len(self._active_sessions),
                "active_sessions": active_sessions,
                "expired_sessions": expired_sessions,
                "total_queries": total_queries,
                "avg_session_duration_minutes": avg_session_duration
            }
    
    def _load_active_sessions(self):
        """Carga sesiones activas desde disco"""
        sessions_dir = Path(self.config.sessions_dir)
        if not sessions_dir.exists():
            return
        
        loaded_count = 0
        for session_file in sessions_dir.glob("*.json"):
            try:
                session_id = session_file.stem
                session = UserSession(session_id, config=self.config)
                
                if session.is_active():
                    self._active_sessions[session_id] = session
                    loaded_count += 1
                    
            except Exception as e:
                logger.warning(f"Error cargando sesión {session_file}: {e}")
        
        logger.info(f"Cargadas {loaded_count} sesiones activas desde disco")
    
    def _start_cleanup_thread(self):
        """Inicia el thread de limpieza automática"""
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_worker,
            daemon=True
        )
        self._cleanup_thread.start()
    
    def _cleanup_worker(self):
        """Worker para limpieza automática de sesiones"""
        while not self._stop_cleanup.is_set():
            try:
                self._cleanup_expired_sessions()
                time.sleep(self.config.auto_save_interval_seconds)
            except Exception as e:
                logger.error(f"Error en limpieza de sesiones: {e}")
    
    def _cleanup_expired_sessions(self):
        """Limpia sesiones expiradas"""
        with self._session_lock:
            expired_sessions = []
            
            for session_id, session in self._active_sessions.items():
                if session.is_expired():
                    session.status = SessionStatus.EXPIRED
                    expired_sessions.append(session_id)
            
            for session_id in expired_sessions:
                del self._active_sessions[session_id]
                logger.debug(f"Sesión {session_id} limpiada por expiración")
    
    def shutdown(self):
        """Cierra el gestor de sesiones"""
        # Detener limpieza
        if self._cleanup_thread:
            self._stop_cleanup.set()
            self._cleanup_thread.join(timeout=5)
        
        # Guardar todas las sesiones activas
        with self._session_lock:
            for session in self._active_sessions.values():
                session._save_session()
        
        logger.info("SessionManager cerrado")


# ============= Funciones de utilidad =============

def create_session_manager(
    sessions_dir: str = "./data/sessions",
    session_timeout_minutes: int = 120,
    auto_save_enabled: bool = True,
    enable_context_tracking: bool = True
) -> SessionManager:
    """
    Factory function para crear un SessionManager
    
    Args:
        sessions_dir: Directorio para guardar sesiones
        session_timeout_minutes: Tiempo de expiración de sesiones
        auto_save_enabled: Habilitar auto-guardado
        enable_context_tracking: Habilitar tracking de contexto
    
    Returns:
        SessionManager configurado
    """
    config = SessionConfig(
        sessions_dir=sessions_dir,
        session_timeout_minutes=session_timeout_minutes,
        auto_save_enabled=auto_save_enabled,
        enable_context_tracking=enable_context_tracking
    )
    
    return SessionManager(config)


if __name__ == "__main__":
    # Test del session manager
    import logging
    logging.basicConfig(level=logging.INFO)
    
    print("Testing SessionManager...")
    
    # Crear gestor
    manager = create_session_manager(
        sessions_dir="./test_sessions",
        session_timeout_minutes=30,
        auto_save_enabled=True
    )
    
    # Crear sesión
    session_id = manager.create_session("test_user")
    print(f"Sesión creada: {session_id}")
    
    # Agregar consultas
    query_id1 = manager.add_query_to_session(
        session_id, 
        "¿Cuáles son los principios presupuestarios?",
        "Los principios presupuestarios son...",
        processing_time_ms=150.0,
        confidence_score=0.8,
        norms_used=["ley32185"]
    )
    
    query_id2 = manager.add_query_to_session(
        session_id,
        "¿Y el equilibrio fiscal?",
        "El equilibrio fiscal se refiere a...",
        processing_time_ms=120.0,
        confidence_score=0.9,
        norms_used=["ley32185"]
    )
    
    print(f"Consultas agregadas: {query_id1}, {query_id2}")
    
    # Test contexto
    context = manager.get_session_context(session_id)
    print(f"Contexto: {context}")
    
    # Test consultas relacionadas
    related = manager.get_related_queries(session_id, "principios fiscales")
    print(f"Consultas relacionadas: {len(related)}")
    
    # Test feedback
    manager.add_feedback_to_session(session_id, query_id1, "5")
    
    # Obtener sesión
    session = manager.get_session(session_id)
    if session:
        print(f"Historial: {len(session.query_history)} consultas")
        print(f"Métricas: {session.metrics.total_queries} total")
    
    # Estadísticas
    stats = manager.get_session_stats()
    print(f"Estadísticas: {stats}")
    
    # Limpiar
    manager.terminate_session(session_id)
    manager.shutdown()
    
    print("\nSessionManager working correctly!")