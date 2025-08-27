#!/usr/bin/env python3
"""
Intent Classifier para Sistema RAG Híbrido
==========================================

Este módulo clasifica la intención de consultas del usuario para determinar
si deben ser manejadas por:

1. Sistema experto guiado (temas predefinidos)
2. Sistema RAG completo (consultas específicas)
3. Búsqueda directa TF-IDF (consultas textuales libres)

El clasificador utiliza múltiples estrategias:
- Análisis de palabras clave
- Similitud semántica con preguntas expertas
- Patrones de consulta explorativa vs específica
- Detección de referencias legales específicas
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import math


class QueryIntent(Enum):
    """Tipos de intención de consulta."""
    EXPERT_GUIDED = "expert_guided"      # Navegación por temas expertos
    RAG_DIRECT = "rag_direct"           # RAG completo con generación
    TEXT_SEARCH = "text_search"         # Búsqueda directa en textos
    AMBIGUOUS = "ambiguous"             # Requiere clarificación


@dataclass
class ClassificationResult:
    """Resultado de clasificación de intención."""
    intent: QueryIntent
    confidence: float
    theme_suggestions: List[str]
    reasoning: str
    keywords_found: List[str]
    legal_refs_found: List[str]


class IntentClassifier:
    """Clasificador de intenciones para consultas de usuario."""
    
    def __init__(self, themes_file: Optional[Path] = None):
        """Inicializa el clasificador con datos de temas expertos."""
        self.themes_data = {}
        self.expert_questions = []
        self.theme_keywords = {}
        
        if themes_file is None:
            themes_file = Path(__file__).parent / "temas_parsed.json"
        
        if themes_file.exists():
            self.load_themes_data(themes_file)
        
        # Patrones de consultas exploratorias vs específicas
        self.exploratory_patterns = [
            r'\b(qué|que)\s+(es|son|significa|implica)',
            r'\b(cómo|como)\s+(funciona|opera|se\s+aplica)',
            r'\b(cuáles|cuales)\s+(son|están)',
            r'\b(por\s+qué|porque|porqué)',
            r'\b(explica|explícame|dime\s+sobre)',
            r'\b(ayuda|ayúdame)\s+con',
            r'\b(información|info)\s+(sobre|de)',
            r'\b(quiero\s+saber|quisiera\s+saber)'
        ]
        
        self.specific_patterns = [
            r'artículo\s+\d+',
            r'decreto\s+legislativo\s+\d+',
            r'ley\s+\d+',
            r'numeral\s+\d+',
            r'literal\s+[a-z]',
            r'partida\s+\d+\.\d+',
            r'S/\s*\d+',
            r'soles?\s*\d+',
            r'porcentaje|%\s*\d+',
            r'fecha\s+específica|plazo\s+específico'
        ]
        
        # Palabras clave por tema con mayor cobertura
        self.theme_keyword_mapping = {
            'remuneraciones': [
                'remuneración', 'remuneraciones', 'salario', 'sueldo',
                'bonificación', 'bonificaciones', 'aguinaldo', 'escolaridad',
                'incremento', 'aumento', 'reajuste', 'personal', 'contratación',
                'prohibición', 'restricción', 'trabajador', 'empleado'
            ],
            'modificaciones': [
                'modificación', 'modificaciones', 'partida', 'partidas',
                'habilitar', 'anular', 'SIAF', 'presupuestario', 'presupuestaria',
                'transferencia', 'transferencias', 'crédito', 'suplementario', 'DGPP',
                'febrero', 'plazo', 'gobierno local', 'municipal', 'funcional',
                'programático', 'presupuestal', 'APM', 'asignación', 'multianual'
            ],
            'apm': [
                'asignación', 'multianual', 'APM', 'canon', 'sobrecanon',
                'regalía', 'regalías', 'foncor', 'disposición', 'complementaria',
                'mantenimiento', 'seguridad', 'ciudadana', 'inversión',
                'equipamiento', 'regional'
            ],
            'bienes': [
                'viajes', 'vehículo', 'vehículos', 'telefonía', 'móvil',
                'comunicación', 'locación', 'servicios', 'consultoría',
                'consultorías', 'honorarios', 'económica', 'clase',
                'limitación', 'restricción', 'UISP', 'directiva'
            ]
        }
    
    def load_themes_data(self, themes_file: Path) -> None:
        """Carga los datos de temas expertos."""
        try:
            with open(themes_file, 'r', encoding='utf-8') as f:
                self.themes_data = json.load(f)
            
            # Extraer preguntas expertas para similitud
            if 'themes' in self.themes_data:
                for theme_key, theme_data in self.themes_data['themes'].items():
                    questions = theme_data.get('questions', [])
                    self.theme_keywords[theme_key] = set()
                    
                    for question in questions:
                        self.expert_questions.append({
                            'theme': theme_key,
                            'question': question.get('question', ''),
                            'keywords': question.get('keywords', [])
                        })
                        
                        # Acumular keywords por tema
                        self.theme_keywords[theme_key].update(question.get('keywords', []))
                        
                        # Procesar subpreguntas
                        for subq in question.get('subquestions', []):
                            self.expert_questions.append({
                                'theme': theme_key,
                                'question': subq.get('question', ''),
                                'keywords': subq.get('keywords', [])
                            })
                            self.theme_keywords[theme_key].update(subq.get('keywords', []))
            
        except Exception as e:
            print(f"Error cargando temas: {e}")
    
    def extract_legal_references(self, query: str) -> List[str]:
        """Extrae referencias legales específicas de la consulta."""
        patterns = [
            r'artículo\s+\d+',
            r'art\.\s*\d+',
            r'decreto\s+legislativo\s+\d+',
            r'dl\s+\d+',
            r'ley\s+\d+',
            r'numeral\s+\d+\.\d+',
            r'partida\s+\d+\.\d+\.\d+'
        ]
        
        legal_refs = []
        for pattern in patterns:
            matches = re.findall(pattern, query.lower())
            legal_refs.extend(matches)
        
        return legal_refs
    
    def calculate_theme_similarity(self, query: str) -> Dict[str, float]:
        """Calcula similitud de la consulta con cada tema."""
        query_lower = query.lower()
        query_words = set(re.findall(r'\b\w+\b', query_lower))
        
        theme_scores = {}
        
        for theme_key, theme_keywords in self.theme_keywords.items():
            if not theme_keywords:
                theme_scores[theme_key] = 0.0
                continue
            
            # Calcular intersección de palabras
            intersection = query_words.intersection(
                {kw.lower() for kw in theme_keywords}
            )
            
            if not intersection:
                theme_scores[theme_key] = 0.0
                continue
            
            # Score basado en Jaccard similarity y frecuencia
            manual_keywords = self.theme_keyword_mapping.get(theme_key, [])
            manual_intersection = sum(
                1 for kw in manual_keywords if kw.lower() in query_lower
            )
            
            # Combinar similitudes
            jaccard_score = len(intersection) / len(theme_keywords.union(query_words))
            manual_score = manual_intersection / len(manual_keywords) if manual_keywords else 0
            
            # Weighted average
            theme_scores[theme_key] = (jaccard_score * 0.3) + (manual_score * 0.7)
        
        return theme_scores
    
    def detect_query_type(self, query: str) -> Tuple[str, float]:
        """Detecta si la consulta es exploratoria o específica."""
        query_lower = query.lower()
        
        # Contar patrones exploratorios
        exploratory_matches = 0
        for pattern in self.exploratory_patterns:
            if re.search(pattern, query_lower):
                exploratory_matches += 1
        
        # Contar patrones específicos
        specific_matches = 0
        for pattern in self.specific_patterns:
            if re.search(pattern, query_lower):
                specific_matches += 1
        
        # Calcular proporciones
        total_patterns = len(self.exploratory_patterns) + len(self.specific_patterns)
        exploratory_ratio = exploratory_matches / len(self.exploratory_patterns)
        specific_ratio = specific_matches / len(self.specific_patterns)
        
        # Determinar tipo dominante
        if exploratory_ratio > specific_ratio and exploratory_ratio > 0.1:
            return "exploratory", exploratory_ratio
        elif specific_ratio > 0.05:
            return "specific", specific_ratio
        else:
            return "neutral", max(exploratory_ratio, specific_ratio)
    
    def calculate_expert_question_similarity(self, query: str) -> Tuple[str, float, str]:
        """Encuentra la pregunta experta más similar."""
        query_lower = query.lower()
        query_words = set(re.findall(r'\b\w+\b', query_lower))
        
        best_match = None
        best_score = 0.0
        best_theme = ""
        
        for expert_q in self.expert_questions:
            question_lower = expert_q['question'].lower()
            question_words = set(re.findall(r'\b\w+\b', question_lower))
            
            if not question_words:
                continue
            
            # Similitud basada en palabras compartidas
            intersection = query_words.intersection(question_words)
            union = query_words.union(question_words)
            
            if union:
                jaccard_score = len(intersection) / len(union)
                
                # Bonus por keywords específicos
                keyword_bonus = 0.0
                for keyword in expert_q.get('keywords', []):
                    if keyword.lower() in query_lower:
                        keyword_bonus += 0.1
                
                total_score = jaccard_score + min(keyword_bonus, 0.3)
                
                if total_score > best_score:
                    best_score = total_score
                    best_match = expert_q['question']
                    best_theme = expert_q['theme']
        
        return best_theme, best_score, best_match or ""
    
    def classify_query(self, query: str) -> ClassificationResult:
        """Clasifica la intención de una consulta."""
        if not query or len(query.strip()) < 3:
            return ClassificationResult(
                intent=QueryIntent.AMBIGUOUS,
                confidence=0.0,
                theme_suggestions=[],
                reasoning="Consulta muy corta o vacía",
                keywords_found=[],
                legal_refs_found=[]
            )
        
        # Extraer información de la consulta
        legal_refs = self.extract_legal_references(query)
        theme_similarities = self.calculate_theme_similarity(query)
        query_type, type_confidence = self.detect_query_type(query)
        best_theme, expert_similarity, best_question = self.calculate_expert_question_similarity(query)
        
        # Encontrar keywords
        query_lower = query.lower()
        keywords_found = []
        for theme_keywords in self.theme_keyword_mapping.values():
            for keyword in theme_keywords:
                if keyword.lower() in query_lower:
                    keywords_found.append(keyword)
        
        # Lógica de clasificación
        max_theme_score = max(theme_similarities.values()) if theme_similarities else 0.0
        
        # Reglas de decisión
        reasoning_parts = []
        
        # 1. Si hay referencias legales específicas → Priorizar RAG_DIRECT
        if legal_refs and len(legal_refs) >= 1:
            # Consultas complejas con referencias legales van siempre a RAG para respuestas completas
            if len(query.split()) > 8 or any(word in query_lower for word in ["cómo", "cuáles", "qué son", "aplicar", "principios", "presupuesto 2025"]):
                return ClassificationResult(
                    intent=QueryIntent.RAG_DIRECT,
                    confidence=0.85,
                    theme_suggestions=[],
                    reasoning=f"Consulta compleja con referencias legales específicas: {', '.join(legal_refs)}",
                    keywords_found=keywords_found[:5],
                    legal_refs_found=legal_refs
                )
            # Solo preguntas simples van a expert si hay muy alta similitud
            elif max_theme_score > 0.5:  # Aumentado threshold  
                return ClassificationResult(
                    intent=QueryIntent.EXPERT_GUIDED,
                    confidence=min(0.9, max_theme_score + 0.2),
                    theme_suggestions=self._get_top_themes(theme_similarities, 2),
                    reasoning=f"Pregunta simple con referencias legales ({', '.join(legal_refs)}) y muy alta similitud temática ({max_theme_score:.2f})",
                    keywords_found=keywords_found[:5],
                    legal_refs_found=legal_refs
                )
            else:
                return ClassificationResult(
                    intent=QueryIntent.RAG_DIRECT,
                    confidence=0.8,
                    theme_suggestions=[],
                    reasoning=f"Referencias legales específicas: {', '.join(legal_refs)}",
                    keywords_found=keywords_found[:5],
                    legal_refs_found=legal_refs
                )
        
        # 2. Si hay alta similitud con preguntas expertas → EXPERT_GUIDED
        if expert_similarity > 0.25:  # Reducido de 0.4 a 0.25
            reasoning_parts.append(f"Alta similitud con pregunta experta ({expert_similarity:.2f})")
            return ClassificationResult(
                intent=QueryIntent.EXPERT_GUIDED,
                confidence=expert_similarity,
                theme_suggestions=[best_theme] if best_theme else [],
                reasoning=" | ".join(reasoning_parts),
                keywords_found=keywords_found[:5],
                legal_refs_found=legal_refs
            )
        
        # 3. Si es consulta exploratoria con tema claro → EXPERT_GUIDED
        if query_type == "exploratory" and max_theme_score > 0.1:  # Reducido de 0.2 a 0.1
            reasoning_parts.append(f"Consulta exploratoria ({type_confidence:.2f}) con tema identificado ({max_theme_score:.2f})")
            return ClassificationResult(
                intent=QueryIntent.EXPERT_GUIDED,
                confidence=min(0.8, max_theme_score + type_confidence),
                theme_suggestions=self._get_top_themes(theme_similarities, 2),
                reasoning=" | ".join(reasoning_parts),
                keywords_found=keywords_found[:5],
                legal_refs_found=legal_refs
            )
        
        # 4. Si es consulta específica pero sin tema claro → RAG_DIRECT
        if query_type == "specific" and max_theme_score < 0.1:  # Reducido de 0.15 a 0.1
            reasoning_parts.append(f"Consulta específica ({type_confidence:.2f}) sin tema claro")
            return ClassificationResult(
                intent=QueryIntent.RAG_DIRECT,
                confidence=type_confidence,
                theme_suggestions=[],
                reasoning=" | ".join(reasoning_parts),
                keywords_found=keywords_found[:5],
                legal_refs_found=legal_refs
            )
        
        # 5. Si hay tema moderadamente claro → EXPERT_GUIDED
        if max_theme_score > 0.08:  # Reducido de 0.15 a 0.08
            reasoning_parts.append(f"Similitud temática moderada ({max_theme_score:.2f})")
            return ClassificationResult(
                intent=QueryIntent.EXPERT_GUIDED,
                confidence=max_theme_score,
                theme_suggestions=self._get_top_themes(theme_similarities, 2),
                reasoning=" | ".join(reasoning_parts),
                keywords_found=keywords_found[:5],
                legal_refs_found=legal_refs
            )
        
        # 6. Casos específicos de keywords que indican expert_guided
        expert_keywords_count = self._count_expert_keywords(query_lower)
        if expert_keywords_count >= 2:  # Al menos 2 keywords relevantes
            reasoning_parts.append(f"Múltiples keywords de temas expertos ({expert_keywords_count} encontrados)")
            return ClassificationResult(
                intent=QueryIntent.EXPERT_GUIDED,
                confidence=min(0.8, 0.4 + (expert_keywords_count * 0.1)),
                theme_suggestions=self._get_themes_by_keywords(keywords_found),
                reasoning=" | ".join(reasoning_parts),
                keywords_found=keywords_found[:5],
                legal_refs_found=legal_refs
            )
        
        # 7. Fallback: Búsqueda textual si hay keywords relevantes
        if keywords_found:
            reasoning_parts.append(f"Keywords encontrados pero sin tema claro: {', '.join(keywords_found[:3])}")
            return ClassificationResult(
                intent=QueryIntent.TEXT_SEARCH,
                confidence=0.6,
                theme_suggestions=[],
                reasoning=" | ".join(reasoning_parts),
                keywords_found=keywords_found[:5],
                legal_refs_found=legal_refs
            )
        
        # 8. Fallback final: Si la consulta es suficientemente larga → RAG_DIRECT
        if len(query.split()) >= 6:  # Consultas de 6+ palabras van a RAG
            reasoning_parts.append(f"Consulta suficientemente compleja ({len(query.split())} palabras) para RAG")
            return ClassificationResult(
                intent=QueryIntent.RAG_DIRECT,
                confidence=0.7,
                theme_suggestions=[],
                reasoning=" | ".join(reasoning_parts),
                keywords_found=keywords_found,
                legal_refs_found=legal_refs
            )
        
        # 9. Ambiguo (solo para consultas muy cortas/vagas)
        return ClassificationResult(
            intent=QueryIntent.AMBIGUOUS,
            confidence=0.0,
            theme_suggestions=list(self.theme_keywords.keys()),
            reasoning="Consulta muy corta o vaga - no se pudo determinar intención clara",
            keywords_found=keywords_found,
            legal_refs_found=legal_refs
        )
    
    def _count_expert_keywords(self, query_lower: str) -> int:
        """Cuenta keywords importantes de temas expertos."""
        count = 0
        important_keywords = [
            'modificación', 'modificaciones', 'presupuestaria', 'presupuestario',
            'apm', 'asignación', 'multianual', 'transferencia', 'transferencias',
            'partida', 'partidas', 'canon', 'foncor', 'regalía'
        ]
        
        for keyword in important_keywords:
            if keyword.lower() in query_lower:
                count += 1
                
        # Caso especial: APM sin otros contextos debe ir a expert_guided
        if 'apm' in query_lower and len(query_lower.split()) <= 4:
            count += 1  # Bonus para consultas cortas sobre APM
        
        return count
    
    def _get_themes_by_keywords(self, keywords_found: List[str]) -> List[str]:
        """Identifica temas basándose en keywords encontrados."""
        themes = []
        keywords_lower = [kw.lower() for kw in keywords_found]
        
        # Mapear keywords a temas
        theme_mapping = {
            'modificaciones': ['modificación', 'modificaciones', 'presupuestaria', 'transferencia', 'partida'],
            'apm': ['apm', 'asignación', 'multianual', 'canon', 'foncor', 'regalía'],
            'remuneraciones': ['remuneración', 'remuneraciones', 'personal', 'salario', 'aguinaldo'],
            'bienes': ['viajes', 'vehículo', 'telefonía', 'servicios', 'consultoría']
        }
        
        for theme, theme_keywords in theme_mapping.items():
            if any(kw in keywords_lower for kw in theme_keywords):
                themes.append(theme)
        
        return themes[:2]  # Máximo 2 temas
    
    def _get_top_themes(self, theme_similarities: Dict[str, float], top_n: int) -> List[str]:
        """Obtiene los top N temas por similitud."""
        sorted_themes = sorted(theme_similarities.items(), key=lambda x: x[1], reverse=True)
        return [theme for theme, score in sorted_themes[:top_n] if score > 0.05]  # Reducido de 0.1 a 0.05
    
    def get_theme_suggestions(self, query: str, max_suggestions: int = 3) -> List[Dict[str, any]]:
        """Obtiene sugerencias de temas para consultas ambiguas."""
        theme_similarities = self.calculate_theme_similarity(query)
        
        suggestions = []
        for theme_key, score in sorted(theme_similarities.items(), key=lambda x: x[1], reverse=True):
            if score > 0.05 and len(suggestions) < max_suggestions:
                theme_title = ""
                if 'themes' in self.themes_data and theme_key in self.themes_data['themes']:
                    theme_title = self.themes_data['themes'][theme_key].get('title', theme_key)
                
                suggestions.append({
                    'theme_key': theme_key,
                    'theme_title': theme_title,
                    'similarity_score': score,
                    'keywords_matched': list(self.theme_keywords.get(theme_key, set()).intersection(
                        set(re.findall(r'\b\w+\b', query.lower()))
                    ))[:3]
                })
        
        return suggestions


def test_classifier():
    """Función de prueba del clasificador."""
    classifier = IntentClassifier()
    
    test_queries = [
        "¿Por qué están prohibidos los incrementos salariales?",
        "¿Qué dice el artículo 6 sobre remuneraciones?",
        "Explícame sobre las modificaciones presupuestarias",
        "¿Cuál es el monto máximo para aguinaldos según el DL 1057?",
        "Información sobre APM",
        "¿Cómo funcionan las transferencias de partida 2.1?",
        "Restricciones en viajes al exterior",
        "¿Qué es la asignación presupuestaria multianual?",
        "Artículo 9 numeral 9.1 literal g",
        "Cuéntame sobre el presupuesto 2025"
    ]
    
    print("=== TEST DEL CLASIFICADOR DE INTENCIONES ===\n")
    
    for query in test_queries:
        result = classifier.classify_query(query)
        print(f"Consulta: '{query}'")
        print(f"  Intención: {result.intent.value}")
        print(f"  Confianza: {result.confidence:.2f}")
        print(f"  Temas sugeridos: {', '.join(result.theme_suggestions)}")
        print(f"  Keywords: {', '.join(result.keywords_found)}")
        print(f"  Referencias legales: {', '.join(result.legal_refs_found)}")
        print(f"  Razonamiento: {result.reasoning}")
        print("-" * 50)


if __name__ == "__main__":
    test_classifier()