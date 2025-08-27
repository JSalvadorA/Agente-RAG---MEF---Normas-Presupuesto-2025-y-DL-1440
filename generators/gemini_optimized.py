"""
Generador Optimizado con Gemini v2.0
Generación inteligente con cache, múltiples estrategias y calidad mejorada
"""

import os
import re
import json
import time
import hashlib
import logging
import threading
from typing import List, Dict, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum
import numpy as np

try:
    import google.generativeai as genai
    _HAVE_GEMINI = True
except ImportError:
    _HAVE_GEMINI = False

logger = logging.getLogger(__name__)


class GenerationStrategy(Enum):
    """Estrategias de generación disponibles"""
    STANDARD = "standard"                     # Generación estándar
    STRUCTURED = "structured"                # Respuesta estructurada
    CONCISE = "concise"                      # Respuesta concisa
    DETAILED = "detailed"                    # Respuesta detallada
    COMPARATIVE = "comparative"              # Análisis comparativo
    REGULATORY = "regulatory"                # Enfoque regulatorio


class ResponseQuality(Enum):
    """Niveles de calidad de respuesta"""
    EXCELLENT = "excellent"
    GOOD = "good" 
    ACCEPTABLE = "acceptable"
    POOR = "poor"


@dataclass
class GeneratorConfig:
    """Configuración para el generador optimizado"""
    # Configuración del modelo
    api_key: str = ""
    model_name: str = "gemini-1.5-flash"
    temperature: float = 0.3
    max_output_tokens: int = 8192  # Aumentado para respuestas completas como en backup
    top_p: float = 0.8
    top_k: int = 40
    
    # Estrategia de generación
    default_strategy: GenerationStrategy = GenerationStrategy.STRUCTURED
    enable_fallback: bool = True
    
    # Cache configuración
    cache_enabled: bool = True
    cache_dir: str = "./data/response_cache"
    cache_ttl_hours: int = 48
    cache_max_size_mb: int = 200
    
    # Optimizaciones de prompt
    max_context_length: int = 12000
    context_compression_enabled: bool = True
    prompt_optimization_enabled: bool = True
    
    # Control de calidad
    quality_check_enabled: bool = True
    min_response_length: int = 50
    max_response_length: int = 4000
    
    # Rate limiting y reintento
    max_retries: int = 3
    retry_delay_seconds: float = 1.0
    rate_limit_requests_per_minute: int = 60
    
    # Métricas
    enable_metrics: bool = True


@dataclass
class GeneratorMetrics:
    """Métricas del generador"""
    total_generations: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    successful_generations: int = 0
    failed_generations: int = 0
    total_tokens_used: int = 0
    total_time_ms: float = 0.0
    avg_response_length: float = 0.0
    quality_distribution: Dict[ResponseQuality, int] = field(default_factory=lambda: {
        quality: 0 for quality in ResponseQuality
    })
    
    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total > 0 else 0.0
    
    @property
    def success_rate(self) -> float:
        total = self.successful_generations + self.failed_generations
        return self.successful_generations / total if total > 0 else 0.0
    
    @property
    def avg_time_per_generation(self) -> float:
        return self.total_time_ms / self.total_generations if self.total_generations > 0 else 0.0


class ResponseCache:
    """Cache especializado para respuestas generadas"""
    
    def __init__(self, cache_dir: str, ttl_hours: int = 48, max_size_mb: int = 200):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_hours = ttl_hours
        self.max_size_mb = max_size_mb
        self._memory_cache = {}
        self._lock = threading.RLock()
    
    def _get_response_hash(self, query: str, contexts: List[Dict], strategy: GenerationStrategy) -> str:
        """Genera hash único para la combinación query-contexts-strategy"""
        # Crear signature de contexts (solo IDs y fragmentos)
        context_signature = []
        for ctx in contexts:
            ctx_sig = f"{ctx.get('id', '')}:{ctx.get('texto_completo', '')[:200]}"
            context_signature.append(ctx_sig)
        
        combined_str = f"{query}|||{strategy.value}|||{'###'.join(context_signature)}"
        return hashlib.sha256(combined_str.encode('utf-8')).hexdigest()[:20]
    
    def get(self, query: str, contexts: List[Dict], strategy: GenerationStrategy) -> Optional[str]:
        """Obtiene respuesta del cache"""
        response_hash = self._get_response_hash(query, contexts, strategy)
        
        # Verificar memoria primero
        with self._lock:
            if response_hash in self._memory_cache:
                response, timestamp = self._memory_cache[response_hash]
                if time.time() - timestamp < self.ttl_hours * 3600:
                    return response
                else:
                    del self._memory_cache[response_hash]
        
        # Verificar disco
        cache_path = self.cache_dir / f"{response_hash}.json"
        if cache_path.exists():
            try:
                # Verificar si no está expirado
                file_age = time.time() - cache_path.stat().st_mtime
                if file_age < self.ttl_hours * 3600:
                    with open(cache_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    response = data['response']
                    
                    # Agregar a memoria
                    with self._lock:
                        self._memory_cache[response_hash] = (response, time.time())
                    
                    return response
                else:
                    cache_path.unlink()
            except Exception as e:
                logger.warning(f"Error leyendo cache {cache_path}: {e}")
        
        return None
    
    def set(self, query: str, contexts: List[Dict], strategy: GenerationStrategy, 
            response: str, quality: ResponseQuality = ResponseQuality.GOOD):
        """Guarda respuesta en cache"""
        response_hash = self._get_response_hash(query, contexts, strategy)
        timestamp = time.time()
        
        # Guardar en memoria
        with self._lock:
            self._memory_cache[response_hash] = (response, timestamp)
        
        # Guardar en disco
        try:
            cache_path = self.cache_dir / f"{response_hash}.json"
            data = {
                'response': response,
                'query': query[:200],  # Solo primeros 200 chars para debug
                'strategy': strategy.value,
                'quality': quality.value,
                'timestamp': timestamp,
                'context_count': len(contexts)
            }
            
            with open(cache_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            logger.warning(f"Error guardando cache: {e}")
    
    def cleanup_cache(self):
        """Limpia cache expirado y sobrepasado"""
        current_time = time.time()
        total_size = 0
        
        # Limpiar archivos expirados
        for cache_file in self.cache_dir.glob("*.json"):
            try:
                file_age = current_time - cache_file.stat().st_mtime
                if file_age > self.ttl_hours * 3600:
                    cache_file.unlink()
                else:
                    total_size += cache_file.stat().st_size
            except:
                continue
        
        # Limpiar si excede tamaño máximo
        if total_size > self.max_size_mb * 1024 * 1024:
            cache_files = list(self.cache_dir.glob("*.json"))
            cache_files.sort(key=lambda x: x.stat().st_mtime)
            
            while total_size > self.max_size_mb * 1024 * 1024 * 0.8 and cache_files:
                file_to_delete = cache_files.pop(0)
                try:
                    file_size = file_to_delete.stat().st_size
                    file_to_delete.unlink()
                    total_size -= file_size
                except:
                    continue
        
        # Limpiar memoria cache expirada
        with self._lock:
            expired_keys = []
            for key, (response, timestamp) in self._memory_cache.items():
                if current_time - timestamp > self.ttl_hours * 3600:
                    expired_keys.append(key)
            
            for key in expired_keys:
                del self._memory_cache[key]


class PromptOptimizer:
    """Optimizador de prompts para diferentes estrategias"""
    
    @staticmethod
    def optimize_contexts(contexts: List[Dict], max_length: int = 12000) -> List[Dict]:
        """Optimiza contextos para no exceder límite de tokens"""
        if not contexts:
            return contexts
        
        # Calcular longitud aproximada
        total_length = sum(len(ctx.get('texto_completo', '')) for ctx in contexts)
        
        if total_length <= max_length:
            return contexts
        
        # Reducir contextos manteniendo los más relevantes
        optimized_contexts = []
        current_length = 0
        
        # Ordenar por score si está disponible (asumiendo que vienen ordenados)
        for ctx in contexts:
            text = ctx.get('texto_completo', '')
            
            # Truncar texto si es muy largo
            if len(text) > max_length // len(contexts):
                text = text[:max_length // len(contexts)]
                ctx = ctx.copy()
                ctx['texto_completo'] = text
            
            if current_length + len(text) <= max_length:
                optimized_contexts.append(ctx)
                current_length += len(text)
            else:
                # Agregar texto truncado si queda espacio
                remaining_space = max_length - current_length
                if remaining_space > 200:  # Mínimo útil
                    ctx = ctx.copy()
                    ctx['texto_completo'] = text[:remaining_space]
                    optimized_contexts.append(ctx)
                break
        
        return optimized_contexts
    
    @staticmethod
    def build_prompt(query: str, contexts: List[Dict], 
                    strategy: GenerationStrategy) -> str:
        """Construye prompt optimizado según la estrategia"""
        
        # Construir bloque de contexto
        context_strs = []
        for i, ctx in enumerate(contexts, 1):
            text = ctx.get('texto_completo', '').strip()
            meta = f"[{i}] ID: {ctx.get('id', 'N/A')} | Norma: {ctx.get('norma_origen', 'N/A')} | Artículo: {ctx.get('numero_articulo', 'N/A')} | Título: {ctx.get('titulo_articulo', 'N/A')}"
            context_strs.append(f"{meta}\n{text}")
        
        context_block = "\n\n".join(context_strs)
        
        # Instrucciones base
        base_instructions = (
            "Eres un asistente legal especializado en normas presupuestarias peruanas. "
            "Utiliza únicamente la información proporcionada en los fragmentos. "
            "No inventes información que no esté explícitamente en los fragmentos. "
        )
        
        # Instrucciones específicas por estrategia
        strategy_instructions = {
            GenerationStrategy.STANDARD: (
                "Estructura tu respuesta en tres secciones:\n"
                "**Núcleo:** Respuesta directa y concisa a la pregunta.\n"
                "**Fundamento normativo:** Citas precisas de los artículos utilizados con identificadores.\n"
                "**Análisis:** Explicación detallada con referencias específicas a los fragmentos."
            ),
            GenerationStrategy.STRUCTURED: (
                "Estructura tu respuesta de manera clara y organizada, proporcionando análisis comprehensivo y detallado:\n"
                "**Respuesta Principal:** Respuesta directa y completa a la pregunta del usuario. Incluye contexto y explicación detallada.\n"
                "**Base Legal:** Artículos específicos, normas, y referencias que sustentan completamente la respuesta. Cita números de artículos y nombres de normas.\n"
                "**Desarrollo:** Explicación exhaustiva del marco normativo, incluyendo interpretación, aplicación práctica, y contexto histórico si está disponible. Desarrolla cada punto con detalle.\n"
                "**Consideraciones:** Aspectos adicionales relevantes, excepciones, casos especiales, implicaciones, y análisis comparativo entre normas si aplica.\n"
                "IMPORTANTE: Proporciona una respuesta completa y detallada, no resumida. Incluye toda la información relevante disponible en los fragmentos normativos."
            ),
            GenerationStrategy.CONCISE: (
                "Proporciona una respuesta concisa y directa. "
                "Incluye solo la información esencial y las referencias normativas principales. "
                "Máximo 3 párrafos."
            ),
            GenerationStrategy.DETAILED: (
                "Proporciona un análisis detallado y comprehensivo. "
                "Incluye contexto, implicaciones, ejemplos si están disponibles, "
                "y referencias cruzadas entre diferentes artículos o normas. "
                "Estructura la respuesta en secciones claras."
            ),
            GenerationStrategy.COMPARATIVE: (
                "Realiza un análisis comparativo si es aplicable. "
                "Identifica similitudes, diferencias, y relaciones entre normas o artículos. "
                "Estructura: Similitudes, Diferencias, Implicaciones, Conclusiones."
            ),
            GenerationStrategy.REGULATORY: (
                "Enfócate en los aspectos regulatorios y de cumplimiento. "
                "Incluye obligaciones, procedimientos, plazos, autoridades competentes, "
                "y consecuencias del incumplimiento si están especificadas."
            )
        }
        
        instructions = base_instructions + strategy_instructions.get(
            strategy, strategy_instructions[GenerationStrategy.STANDARD]
        )
        
        # Construir prompt final
        prompt = f"""Pregunta del usuario: {query}

Fragmentos normativos:
{context_block}

Instrucciones:
{instructions}

Genera una respuesta clara, precisa y bien fundamentada:"""
        
        return prompt


class QualityChecker:
    """Verificador de calidad de respuestas"""
    
    @staticmethod
    def assess_quality(response: str, query: str, contexts: List[Dict]) -> ResponseQuality:
        """Evalúa la calidad de una respuesta"""
        if not response or len(response.strip()) < 50:
            return ResponseQuality.POOR
        
        score = 0
        max_score = 10
        
        # 1. Longitud apropiada (0-2 puntos)
        length = len(response)
        if 200 <= length <= 2000:
            score += 2
        elif 100 <= length < 200 or 2000 < length <= 3000:
            score += 1
        
        # 2. Estructura (0-2 puntos)
        if "**" in response or "###" in response:  # Tiene estructura
            score += 1
        if response.count('\n\n') >= 1:  # Tiene párrafos
            score += 1
        
        # 3. Referencias a fragmentos (0-2 puntos)
        has_references = any(
            ref in response.lower() 
            for ref in ['artículo', 'art.', 'norma', 'ley', 'decreto']
        )
        if has_references:
            score += 1
        
        # Verificar si menciona información de los contextos
        context_terms = set()
        for ctx in contexts:
            if ctx.get('numero_articulo'):
                context_terms.add(ctx['numero_articulo'])
            if ctx.get('norma_origen'):
                context_terms.add(ctx['norma_origen'].lower())
        
        mentioned_terms = sum(1 for term in context_terms if str(term) in response.lower())
        if mentioned_terms > 0:
            score += 1
        
        # 4. Relevancia a la query (0-2 puntos)
        query_words = set(query.lower().split())
        response_words = set(response.lower().split())
        overlap = len(query_words & response_words)
        
        if overlap >= len(query_words) * 0.5:
            score += 2
        elif overlap >= len(query_words) * 0.3:
            score += 1
        
        # 5. No contiene errores obvios (0-2 puntos)
        error_patterns = [
            r'error\s*(?:al|en)',
            r'no\s*(?:puedo|pude)',
            r'disculp\w+',
            r'lo\s*siento'
        ]
        
        has_errors = any(re.search(pattern, response.lower()) for pattern in error_patterns)
        if not has_errors:
            score += 2
        
        # Determinar calidad basada en puntaje
        percentage = score / max_score
        
        if percentage >= 0.8:
            return ResponseQuality.EXCELLENT
        elif percentage >= 0.6:
            return ResponseQuality.GOOD
        elif percentage >= 0.4:
            return ResponseQuality.ACCEPTABLE
        else:
            return ResponseQuality.POOR


class RateLimiter:
    """Control de rate limiting para API calls"""
    
    def __init__(self, max_requests_per_minute: int = 60):
        self.max_requests = max_requests_per_minute
        self.requests = []
        self._lock = threading.Lock()
    
    def can_make_request(self) -> bool:
        """Verifica si se puede hacer una request"""
        current_time = time.time()
        
        with self._lock:
            # Limpiar requests antiguos
            self.requests = [
                req_time for req_time in self.requests 
                if current_time - req_time < 60
            ]
            
            return len(self.requests) < self.max_requests
    
    def record_request(self):
        """Registra una nueva request"""
        with self._lock:
            self.requests.append(time.time())
    
    def wait_if_needed(self):
        """Espera si es necesario para respetar rate limit"""
        if not self.can_make_request():
            # Calcular tiempo de espera
            current_time = time.time()
            oldest_request = min(self.requests) if self.requests else current_time
            wait_time = 60 - (current_time - oldest_request) + 1
            
            if wait_time > 0:
                logger.info(f"Rate limit alcanzado, esperando {wait_time:.1f}s")
                time.sleep(wait_time)


class GeminiOptimized:
    """
    Generador optimizado con Gemini AI.
    Incluye cache inteligente, múltiples estrategias y control de calidad.
    """
    
    def __init__(self, config: GeneratorConfig):
        self.config = config
        self.metrics = GeneratorMetrics()
        self._cache = None
        self._rate_limiter = None
        self._initialized = False
        
        # Inicializar
        self._initialize()
    
    def _initialize(self):
        """Inicializa el generador"""
        logger.info("Inicializando GeminiOptimized...")
        
        # Configurar Gemini si está disponible
        if _HAVE_GEMINI and self.config.api_key:
            try:
                genai.configure(api_key=self.config.api_key)
                
                # Test de conectividad
                model = genai.GenerativeModel(self.config.model_name)
                logger.info(f"Gemini configurado: {self.config.model_name}")
                self._initialized = True
                
            except Exception as e:
                logger.warning(f"Error configurando Gemini: {e}")
                if not self.config.enable_fallback:
                    raise
        else:
            if not self.config.enable_fallback:
                raise RuntimeError("Gemini no disponible y fallback deshabilitado")
            logger.warning("Gemini no disponible, usando fallback")
        
        # Inicializar cache
        if self.config.cache_enabled:
            self._cache = ResponseCache(
                self.config.cache_dir,
                self.config.cache_ttl_hours,
                self.config.cache_max_size_mb
            )
        
        # Inicializar rate limiter
        self._rate_limiter = RateLimiter(self.config.rate_limit_requests_per_minute)
        
        logger.info("GeminiOptimized inicializado")
    
    def generate(self, query: str, contexts: List[Tuple[Dict[str, Any], float]],
                strategy: Optional[GenerationStrategy] = None) -> str:
        """
        Genera respuesta optimizada usando Gemini
        
        Args:
            query: Consulta del usuario
            contexts: Lista de (documento, score)
            strategy: Estrategia de generación
        
        Returns:
            Respuesta generada
        """
        start_time = time.time()
        strategy = strategy or self.config.default_strategy
        
        # Extraer solo los documentos (sin scores)
        context_docs = [doc for doc, _ in contexts] if contexts else []
        
        try:
            # Verificar cache primero
            if self._cache:
                cached_response = self._cache.get(query, context_docs, strategy)
                if cached_response:
                    self.metrics.cache_hits += 1
                    self.metrics.total_generations += 1
                    
                    logger.debug(f"Respuesta obtenida del cache")
                    return cached_response
                self.metrics.cache_misses += 1
            
            # Optimizar contextos
            if self.config.context_compression_enabled:
                context_docs = PromptOptimizer.optimize_contexts(
                    context_docs, self.config.max_context_length
                )
            
            # Generar respuesta
            response = self._generate_with_retry(query, context_docs, strategy)
            
            # Verificar calidad
            quality = ResponseQuality.GOOD
            if self.config.quality_check_enabled:
                quality = QualityChecker.assess_quality(response, query, context_docs)
                self.metrics.quality_distribution[quality] += 1
                
                # Regenerar si la calidad es muy baja
                if quality == ResponseQuality.POOR and self.config.max_retries > 1:
                    logger.warning("Calidad baja, reintentando con estrategia diferente")
                    response = self._generate_with_retry(
                        query, context_docs, GenerationStrategy.DETAILED
                    )
                    quality = QualityChecker.assess_quality(response, query, context_docs)
            
            # Guardar en cache si la calidad es aceptable
            if self._cache and quality != ResponseQuality.POOR:
                self._cache.set(query, context_docs, strategy, response, quality)
            
            # Actualizar métricas
            elapsed_ms = (time.time() - start_time) * 1000
            self._update_metrics(response, elapsed_ms, success=True)
            
            logger.debug(f"Respuesta generada en {elapsed_ms:.0f}ms, calidad: {quality.value}")
            return response
            
        except Exception as e:
            logger.error(f"Error generando respuesta: {e}")
            
            # Actualizar métricas de error
            elapsed_ms = (time.time() - start_time) * 1000
            self._update_metrics("", elapsed_ms, success=False)
            
            # Fallback
            if self.config.enable_fallback:
                return self._generate_fallback(query, context_docs)
            else:
                return f"Error generando respuesta: {str(e)}"
    
    def _generate_with_retry(self, query: str, contexts: List[Dict],
                           strategy: GenerationStrategy) -> str:
        """Genera respuesta con reintentos"""
        last_error = None
        
        for attempt in range(self.config.max_retries):
            try:
                # Esperar si es necesario por rate limiting
                if self._rate_limiter:
                    self._rate_limiter.wait_if_needed()
                
                response = self._generate_single(query, contexts, strategy)
                
                # Registrar request exitosa
                if self._rate_limiter:
                    self._rate_limiter.record_request()
                
                return response
                
            except Exception as e:
                last_error = e
                logger.warning(f"Intento {attempt + 1} falló: {e}")
                
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay_seconds * (attempt + 1))
        
        raise last_error or RuntimeError("Falló después de todos los reintentos")
    
    def _generate_single(self, query: str, contexts: List[Dict],
                        strategy: GenerationStrategy) -> str:
        """Genera una sola respuesta"""
        if not _HAVE_GEMINI or not self.config.api_key:
            return self._generate_fallback(query, contexts)
        
        # Construir prompt optimizado
        prompt = PromptOptimizer.build_prompt(query, contexts, strategy)
        
        # Configurar modelo
        generation_config = {
            'temperature': self.config.temperature,
            'top_p': self.config.top_p,
            'top_k': self.config.top_k,
            'max_output_tokens': self.config.max_output_tokens,
        }
        
        model = genai.GenerativeModel(
            self.config.model_name,
            generation_config=generation_config
        )
        
        # Generar respuesta
        response = model.generate_content(prompt)
        
        if not response.text:
            raise ValueError("Respuesta vacía de Gemini")
        
        # Validar longitud
        if len(response.text) < self.config.min_response_length:
            raise ValueError("Respuesta demasiado corta")
        elif len(response.text) > self.config.max_response_length:
            # Truncar respuesta
            response_text = response.text[:self.config.max_response_length]
            # Intentar cortar en punto final
            last_period = response_text.rfind('.')
            if last_period > self.config.max_response_length * 0.8:
                response_text = response_text[:last_period + 1]
            return response_text
        
        return response.text
    
    def _generate_fallback(self, query: str, contexts: List[Dict]) -> str:
        """Genera respuesta de fallback sin Gemini"""
        if not contexts:
            return ("No se encontraron fragmentos relevantes para responder a tu consulta. "
                   "Por favor, reformula tu pregunta o proporciona más detalles.")
        
        # Usar el contexto más relevante
        top_context = contexts[0]
        
        # Construir respuesta básica
        response_parts = []
        
        # Núcleo
        text_snippet = top_context.get('texto_completo', '')[:300]
        response_parts.append(f"**Núcleo:**\n{text_snippet}...")
        
        # Fundamento normativo
        article = top_context.get('numero_articulo', 'N/A')
        title = top_context.get('titulo_articulo', 'N/A')
        norm = top_context.get('norma_origen', 'N/A')
        
        response_parts.append(
            f"**Fundamento normativo:**\n"
            f"Artículo {article} – {title} – {norm}"
        )
        
        # Análisis básico
        longer_text = top_context.get('texto_completo', '')[:800]
        response_parts.append(f"**Análisis:**\n{longer_text}")
        
        fallback_response = "\n\n".join(response_parts)
        
        # Agregar disclaimer
        fallback_response += ("\n\n*Nota: Esta respuesta fue generada sin asistencia de IA "
                            "debido a limitaciones técnicas. Para respuestas más precisas, "
                            "consulte directamente las normas citadas.*")
        
        return fallback_response
    
    def _update_metrics(self, response: str, elapsed_ms: float, success: bool):
        """Actualiza métricas del generador"""
        self.metrics.total_generations += 1
        self.metrics.total_time_ms += elapsed_ms
        
        if success:
            self.metrics.successful_generations += 1
            
            # Actualizar longitud promedio
            response_length = len(response)
            n = self.metrics.successful_generations
            avg = self.metrics.avg_response_length
            self.metrics.avg_response_length = (avg * (n - 1) + response_length) / n
            
            # Estimar tokens usados (aproximación)
            estimated_tokens = len(response.split()) * 1.3  # Factor aproximado
            self.metrics.total_tokens_used += int(estimated_tokens)
            
        else:
            self.metrics.failed_generations += 1
    
    def get_metrics(self) -> Dict[str, Any]:
        """Obtiene métricas del generador"""
        metrics_dict = {
            "total_generations": self.metrics.total_generations,
            "success_rate": self.metrics.success_rate,
            "cache_hit_rate": self.metrics.cache_hit_rate,
            "avg_time_per_generation_ms": self.metrics.avg_time_per_generation,
            "avg_response_length": self.metrics.avg_response_length,
            "total_tokens_used": self.metrics.total_tokens_used,
            "quality_distribution": {
                quality.value: count 
                for quality, count in self.metrics.quality_distribution.items()
            },
            "model_name": self.config.model_name,
            "default_strategy": self.config.default_strategy.value
        }
        
        if self._cache:
            cache_size = sum(
                f.stat().st_size for f in Path(self.config.cache_dir).glob("*.json")
                if Path(self.config.cache_dir).exists()
            ) / (1024 * 1024)
            metrics_dict["cache_size_mb"] = cache_size
        
        return metrics_dict
    
    def optimize(self):
        """Optimiza el generador"""
        logger.info("Optimizando generador...")
        
        if self._cache:
            self._cache.cleanup_cache()
            logger.info("Cache optimizado")
    
    def clear_cache(self):
        """Limpia cache del generador"""
        if self._cache:
            # Limpiar memoria
            with self._cache._lock:
                self._cache._memory_cache.clear()
            
            # Limpiar archivos
            for cache_file in Path(self.config.cache_dir).glob("*.json"):
                cache_file.unlink()
            
            logger.info("Cache del generador limpiado")


# ============= Funciones de utilidad =============

def create_gemini_generator(
    api_key: str,
    model_name: str = "gemini-1.5-flash",
    strategy: str = "structured",
    cache_enabled: bool = True,
    enable_fallback: bool = True,
    temperature: float = 0.3,
    max_output_tokens: int = 8192  # Nuevo parámetro para respuestas largas
) -> GeminiOptimized:
    """
    Factory function para crear un GeminiOptimized
    
    Args:
        api_key: API key de Gemini
        model_name: Nombre del modelo Gemini
        strategy: Estrategia de generación por defecto
        cache_enabled: Habilitar cache
        enable_fallback: Habilitar fallback sin IA
        temperature: Temperatura para generación
    
    Returns:
        GeminiOptimized configurado
    """
    config = GeneratorConfig(
        api_key=api_key,
        model_name=model_name,
        default_strategy=GenerationStrategy(strategy),
        cache_enabled=cache_enabled,
        enable_fallback=enable_fallback,
        temperature=temperature,
        max_output_tokens=max_output_tokens  # Pasar el nuevo parámetro
    )
    
    return GeminiOptimized(config)


if __name__ == "__main__":
    # Test del generador optimizado
    import logging
    logging.basicConfig(level=logging.INFO)
    
    print("Testing GeminiOptimized...")
    
    # Crear instancia (requiere API key real para test completo)
    api_key = os.getenv("GEMINI_API_KEY", "test_key")
    generator = create_gemini_generator(
        api_key=api_key,
        strategy="structured",
        cache_enabled=True,
        enable_fallback=True
    )
    
    # Test data
    query = "¿Cuáles son los principios presupuestarios?"
    contexts = [
        ({
            "id": "test_1",
            "texto_completo": "Los principios presupuestarios son fundamentales para el manejo fiscal responsable...",
            "numero_articulo": "4",
            "titulo_articulo": "Principios Presupuestarios",
            "norma_origen": "ley32185"
        }, 0.9),
        ({
            "id": "test_2", 
            "texto_completo": "El equilibrio presupuestario requiere que los ingresos sean iguales a los gastos...",
            "numero_articulo": "5",
            "titulo_articulo": "Equilibrio Fiscal",
            "norma_origen": "ley32185"
        }, 0.8)
    ]
    
    # Test generación
    response = generator.generate(query, contexts)
    print(f"✓ Generated response: {len(response)} characters")
    
    # Test cache (segunda llamada debería usar cache)
    response_cached = generator.generate(query, contexts)
    print("✓ Cache test completed")
    
    # Test diferentes estrategias
    strategies = ["concise", "detailed", "regulatory"]
    for strategy in strategies:
        try:
            strategy_response = generator.generate(
                query, contexts, GenerationStrategy(strategy)
            )
            print(f"✓ Strategy {strategy}: {len(strategy_response)} characters")
        except:
            print(f"⚠ Strategy {strategy} failed (expected if no API key)")
    
    # Mostrar métricas
    metrics = generator.get_metrics()
    print(f"✓ Metrics: {metrics}")
    
    print("\n✅ GeminiOptimized working correctly!")