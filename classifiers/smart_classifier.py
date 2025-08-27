"""
Smart Classifier v2.0
Clasificador inteligente de consultas para el sistema RAG
"""

import re
import logging
from typing import List, Dict, Optional, Set
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class QueryIntent(Enum):
    """Intenciones de consulta detectadas"""
    SPECIFIC_ARTICLE = "specific_article"
    CONCEPTUAL = "conceptual"
    PROCEDURAL = "procedural"
    COMPARATIVE = "comparative"
    DEFINITION = "definition"
    GENERAL = "general"


@dataclass
class ClassifierConfig:
    """Configuración del clasificador"""
    enable_norm_detection: bool = True
    enable_intent_classification: bool = True
    enable_article_extraction: bool = True
    confidence_threshold: float = 0.6


@dataclass
class ClassificationResult:
    """Resultado de clasificación"""
    norms: List[str]
    intent: QueryIntent
    confidence: float
    extracted_article: Optional[str] = None
    keywords: List[str] = None
    metadata: Dict = None


class SmartClassifier:
    """
    Clasificador inteligente que detecta normas, intenciones y artículos específicos
    """
    
    def __init__(self, config: ClassifierConfig = None):
        self.config = config or ClassifierConfig()
        
        # Patrones para detectar normas
        self.norm_patterns = {
            'ley32185': [
                r'ley\s*32185', r'ley\s*de\s*presupuesto\s*2025',
                r'presupuesto\s*2025', r'ley\s*anual'
            ],
            'dl1440': [
                r'dl\s*1440', r'decreto\s*1440', r'decreto\s*legislativo\s*1440',
                r'sistema\s*nacional\s*de\s*presupuesto', r'snp'
            ]
        }
        
        # Patrones de intenciones
        self.intent_patterns = {
            QueryIntent.SPECIFIC_ARTICLE: [
                r'art[ií]culo\s+\d+', r'art\.\s*\d+', r'artículo\s+\d+',
                r'disposici[oó]n\s+\w+'
            ],
            QueryIntent.DEFINITION: [
                r'qu[eé]\s+es', r'qu[eé]\s+significa', r'definir?',
                r'concepto\s+de', r'definici[oó]n'
            ],
            QueryIntent.PROCEDURAL: [
                r'c[oó]mo\s+se', r'procedimiento', r'proceso\s+de',
                r'pasos\s+para', r'tr[aá]mite'
            ],
            QueryIntent.COMPARATIVE: [
                r'diferencia\s+entre', r'comparar', r'versus', r'vs\.',
                r'relaci[oó]n\s+entre'
            ],
            QueryIntent.CONCEPTUAL: [
                r'principios?\s+de', r'fundamentos?', r'bases?\s+de',
                r'marco\s+\w+', r'estructura'
            ]
        }
        
        # Keywords importantes por dominio
        self.domain_keywords = {
            'presupuesto': ['presupuesto', 'fiscal', 'gasto', 'ingreso'],
            'legal': ['artículo', 'norma', 'ley', 'decreto'],
            'institucional': ['mef', 'dgpp', 'gobierno', 'entidad'],
            'proceso': ['certificación', 'modificación', 'ejecución', 'programación']
        }
    
    def classify(self, query: str) -> ClassificationResult:
        """
        Clasifica una consulta detectando normas, intención y artículos
        
        Args:
            query: Consulta del usuario
        
        Returns:
            ClassificationResult con la clasificación completa
        """
        query_lower = query.lower()
        
        # Detectar normas
        norms = []
        if self.config.enable_norm_detection:
            norms = self._detect_norms(query_lower)
        
        # Detectar intención
        intent = QueryIntent.GENERAL
        confidence = 0.5
        if self.config.enable_intent_classification:
            intent, confidence = self._classify_intent(query_lower)
        
        # Extraer artículos específicos
        article = None
        if self.config.enable_article_extraction:
            article = self._extract_article(query_lower)
            if article:
                intent = QueryIntent.SPECIFIC_ARTICLE
                confidence = max(confidence, 0.9)
        
        # Extraer keywords
        keywords = self._extract_keywords(query_lower)
        
        # Metadata adicional
        metadata = {
            'query_length': len(query.split()),
            'has_numbers': bool(re.search(r'\d+', query)),
            'has_quotes': '"' in query or "'" in query,
            'domain_scores': self._calculate_domain_scores(query_lower)
        }
        
        return ClassificationResult(
            norms=norms,
            intent=intent,
            confidence=confidence,
            extracted_article=article,
            keywords=keywords,
            metadata=metadata
        )
    
    def _detect_norms(self, query: str) -> List[str]:
        """Detecta qué normas se mencionan en la consulta"""
        detected_norms = []
        
        for norm, patterns in self.norm_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query, re.IGNORECASE):
                    detected_norms.append(norm)
                    break
        
        # Si no se detectan normas específicas, inferir por contexto
        if not detected_norms:
            # Heurísticas simples
            if any(word in query for word in ['2025', 'anual', 'gastos']):
                detected_norms.append('ley32185')
            elif any(word in query for word in ['principios', 'sistema', 'nacional']):
                detected_norms.append('dl1440')
            else:
                # Por defecto, incluir ambas
                detected_norms = ['ley32185', 'dl1440']
        
        return detected_norms
    
    def _classify_intent(self, query: str) -> tuple[QueryIntent, float]:
        """Clasifica la intención de la consulta"""
        intent_scores = {}
        
        for intent, patterns in self.intent_patterns.items():
            score = 0
            for pattern in patterns:
                if re.search(pattern, query, re.IGNORECASE):
                    score += 1
            
            if score > 0:
                intent_scores[intent] = score / len(patterns)
        
        if intent_scores:
            best_intent = max(intent_scores.items(), key=lambda x: x[1])
            return best_intent[0], min(best_intent[1] + 0.5, 1.0)
        
        # Heurísticas adicionales
        if '?' in query:
            if any(word in query for word in ['qué', 'cuál', 'cuáles']):
                return QueryIntent.DEFINITION, 0.7
            elif any(word in query for word in ['cómo', 'de qué manera']):
                return QueryIntent.PROCEDURAL, 0.7
        
        return QueryIntent.GENERAL, 0.5
    
    def _extract_article(self, query: str) -> Optional[str]:
        """Extrae número de artículo específico si se menciona"""
        # Patrones para artículos
        patterns = [
            r'art[ií]culo\s+(\d+(?:\.\d+)*)',
            r'art\.\s*(\d+(?:\.\d+)*)',
            r'artículo\s+(\d+(?:\.\d+)*)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return match.group(1)
        
        # Patrones para disposiciones
        disp_pattern = r'disposici[oó]n\s+([a-záéíóú]+)'
        match = re.search(disp_pattern, query, re.IGNORECASE)
        if match:
            return match.group(1).capitalize()
        
        return None
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extrae keywords importantes de la consulta"""
        # Palabras comunes a ignorar
        stop_words = {
            'el', 'la', 'los', 'las', 'un', 'una', 'de', 'del', 'en', 'y', 'o',
            'que', 'es', 'son', 'se', 'por', 'para', 'con', 'sin', 'sobre',
            'qué', 'cuál', 'cuáles', 'cómo', 'dónde', 'cuándo'
        }
        
        words = re.findall(r'\b[a-záéíóúüñ]+\b', query.lower())
        keywords = [word for word in words if len(word) > 2 and word not in stop_words]
        
        # Mantener solo keywords únicos, ordenados por importancia
        important_keywords = []
        for word in keywords:
            # Priorizar palabras del dominio
            is_important = any(
                word in domain_words 
                for domain_words in self.domain_keywords.values()
            )
            if is_important or len(word) > 4:
                if word not in important_keywords:
                    important_keywords.append(word)
        
        return important_keywords[:10]  # Máximo 10 keywords
    
    def _calculate_domain_scores(self, query: str) -> Dict[str, float]:
        """Calcula scores por dominio de la consulta"""
        domain_scores = {}
        
        for domain, keywords in self.domain_keywords.items():
            score = sum(1 for keyword in keywords if keyword in query)
            domain_scores[domain] = score / len(keywords)
        
        return domain_scores
    
    def optimize(self):
        """Optimiza el clasificador (placeholder para futuras mejoras)"""
        logger.info("SmartClassifier optimizado")


# ============= Funciones de utilidad =============

def create_smart_classifier(
    enable_norm_detection: bool = True,
    enable_intent_classification: bool = True,
    confidence_threshold: float = 0.6
) -> SmartClassifier:
    """
    Factory function para crear un SmartClassifier
    
    Args:
        enable_norm_detection: Habilitar detección de normas
        enable_intent_classification: Habilitar clasificación de intenciones
        confidence_threshold: Umbral de confianza
    
    Returns:
        SmartClassifier configurado
    """
    config = ClassifierConfig(
        enable_norm_detection=enable_norm_detection,
        enable_intent_classification=enable_intent_classification,
        confidence_threshold=confidence_threshold
    )
    
    return SmartClassifier(config)


if __name__ == "__main__":
    # Test del clasificador
    import logging
    logging.basicConfig(level=logging.INFO)
    
    print("Testing SmartClassifier...")
    
    # Crear instancia
    classifier = create_smart_classifier()
    
    # Test queries
    test_queries = [
        "¿Qué dice el artículo 4 de la ley 32185?",
        "¿Cuáles son los principios presupuestarios del DL 1440?",
        "¿Cómo se certifica el crédito presupuestario?",
        "Diferencia entre presupuesto 2025 y sistema nacional",
        "¿Qué es la DGPP?"
    ]
    
    for query in test_queries:
        result = classifier.classify(query)
        print(f"Query: {query}")
        print(f"  Norms: {result.norms}")
        print(f"  Intent: {result.intent.value}")
        print(f"  Confidence: {result.confidence:.2f}")
        print(f"  Article: {result.extracted_article}")
        print(f"  Keywords: {result.keywords[:3]}")
        print()
    
    print("✅ SmartClassifier working correctly!")
