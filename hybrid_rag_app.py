#!/usr/bin/env python3
"""
Sistema RAG Híbrido - Arquitectura Unificada
=============================================

Este módulo implementa la arquitectura híbrida que combina:
1. Sistema RAG completo (ui_app.py) - Para consultas específicas
2. Sistema de temas expertos (presupuesto_ui_app.py) - Para navegación guiada
3. Clasificador de intenciones (intent_classifier.py) - Para routing inteligente

La aplicación detecta automáticamente el tipo de consulta y rutea al
sistema más apropiado, proporcionando la mejor experiencia de usuario.

Para ejecutar:
    streamlit run hybrid_rag_app.py --server.port 8505

Fecha: 2025-08-20
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any

import streamlit as st

# Asegurar path para imports
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

# Cargar variables de entorno desde .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # config_settings.py maneja la carga del .env
except Exception as e:
    pass  # Silencioso para evitar mensajes duplicados

# Importar componentes del sistema RAG original
try:
    from data_loader import load_segments
    from pipeline.hybrid_retriever_v2 import create_hybrid_retriever, RetrievalStrategy
    from generators.gemini_optimized import create_gemini_generator
    from core.session_manager import create_session_manager
    RAG_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Sistema RAG completo no disponible: {e}")
    RAG_AVAILABLE = False

# Importar componentes propios
from intent_classifier import IntentClassifier, QueryIntent


class HybridRAGSystem:
    """Sistema RAG híbrido que combina múltiples enfoques."""
    
    def __init__(self):
        """Inicializa todos los componentes del sistema híbrido."""
        self.current_dir = Path(__file__).parent
        
        # Componentes básicos
        self.intent_classifier = IntentClassifier()
        self.themes_data = self.load_themes_data()
        
        # Componentes RAG completo (si disponible)
        self.rag_components = None
        if RAG_AVAILABLE:
            self.initialize_rag_components()
        
        # Sistema TF-IDF lazy loading - se carga cuando se necesita
        self._tfidf_system_cache = None
    
    @property 
    def tfidf_system(self):
        """Lazy loading para sistema TF-IDF - solo se carga cuando se usa."""
        if self._tfidf_system_cache is None:
            self._tfidf_system_cache = self.initialize_tfidf_system()
        return self._tfidf_system_cache
    
    def load_themes_data(self) -> Dict:
        """Carga los datos de temas expertos parseados."""
        themes_file = self.current_dir / "temas_parsed.json"
        if themes_file.exists():
            try:
                with open(themes_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                st.warning(f"Error cargando temas expertos: {e}")
        return {}
    
    def initialize_rag_components(self) -> None:
        """Inicializa los componentes del sistema RAG completo."""
        try:
            # Cargar segmentos de ambas normas
            data_files = [
                str(self.current_dir / "optimized_default" / "optimized_salida_ley32185_.jsonl"),
                str(self.current_dir / "optimized_default" / "optimized_salida_dl1440_.jsonl"),
            ]
            segments: List[Dict] = load_segments(data_files)
            
            # Crear retriever híbrido
            retriever = create_hybrid_retriever(
                segments=segments,
                default_strategy="adaptive",
                cache_enabled=True,
                final_top_k=5,
            )
            
            # Crear generador optimizado basado en Gemini - DETAILED para respuestas completas
            api_key = os.getenv("GEMINI_API_KEY", "")
            generator = create_gemini_generator(
                api_key=api_key,
                strategy="structured",  # Igual que backup, pero con prompt mejorado
                cache_enabled=True,
                enable_fallback=True,
                temperature=0.3,  # Temperatura baja para consistencia
                max_output_tokens=8192  # Aumentado para respuestas completas como backup
            )
            
            # Crear gestor de sesiones
            sessions_dir = str(self.current_dir / "data" / "sessions")
            session_manager = create_session_manager(
                sessions_dir=sessions_dir,
                enable_context_tracking=True,
            )
            
            self.rag_components = {
                'retriever': retriever,
                'generator': generator,
                'session_manager': session_manager
            }
            
        except Exception as e:
            st.error(f"Error inicializando componentes RAG: {e}")
            self.rag_components = None
    
    def initialize_tfidf_system(self):
        """Inicializa sistema TF-IDF para búsqueda directa."""
        try:
            # Importar componentes requeridos
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            import numpy as np
            
        except ImportError as e:
            print(f"Error importando dependencias TF-IDF: {e}")
            return None
        
        try:
            # Cargar datos JSONL para TF-IDF
            segments = []
            data_files = [
                self.current_dir / "optimized_default" / "optimized_salida_ley32185_.jsonl",
                self.current_dir / "optimized_default" / "optimized_salida_dl1440_.jsonl"
            ]
            
            files_found = []
            for file_path in data_files:
                if file_path.exists():
                    files_found.append(str(file_path.name))
                    with open(file_path, 'r', encoding='utf-8') as f:
                        file_segments = 0
                        for line in f:
                            try:
                                segment = json.loads(line)
                                segments.append(segment)
                                file_segments += 1
                            except json.JSONDecodeError as e:
                                print(f"Error parsing JSON line in {file_path}: {e}")
                                continue
                        print(f"TF-IDF loaded {file_segments} segments from {file_path.name}")
                else:
                    print(f"Data file not found: {file_path}")
            
            if not segments:
                print("No segments found for TF-IDF system")
                return None
            
            print(f"TF-IDF initializing with {len(segments)} total segments from {len(files_found)} files")
            
            # Crear vectorizador TF-IDF
            documents = [seg.get("texto_completo", "") for seg in segments]
            valid_docs = [doc for doc in documents if doc.strip()]
            
            if not valid_docs:
                print("No valid documents found for TF-IDF")
                return None
            
            # Stop words en español básicas
            stop_words = [
                'a', 'al', 'algo', 'algunas', 'algunos', 'ante', 'antes', 'como', 'con', 
                'contra', 'cual', 'cuando', 'de', 'del', 'desde', 'donde', 'durante', 
                'e', 'el', 'ella', 'ellas', 'ellos', 'en', 'entre', 'era', 'es', 'esa', 
                'esas', 'ese', 'eso', 'esos', 'esta', 'está', 'estas', 'este', 'esto', 
                'estos', 'fue', 'ha', 'hay', 'la', 'las', 'le', 'les', 'lo', 'los', 
                'me', 'mi', 'mis', 'muy', 'no', 'nos', 'o', 'para', 'pero', 'por', 
                'que', 'se', 'si', 'sin', 'sobre', 'su', 'sus', 'también', 'te', 
                'todo', 'todos', 'tu', 'tus', 'un', 'una', 'uno', 'unos', 'y', 'ya', 'yo'
            ]
            
            vectorizer = TfidfVectorizer(
                stop_words=stop_words,
                analyzer="word",
                token_pattern=r"\b\w{2,}\b",
                lowercase=True,
                max_features=10000,  # Limitar features para mejor performance
            )
            
            doc_matrix = vectorizer.fit_transform(valid_docs)
            
            print(f"TF-IDF system initialized: {doc_matrix.shape[0]} docs, {doc_matrix.shape[1]} features")
            
            return {
                'vectorizer': vectorizer,
                'doc_matrix': doc_matrix,
                'segments': segments,
                'cosine_similarity': cosine_similarity,
                'np': np,
                'stats': {
                    'total_segments': len(segments),
                    'valid_documents': len(valid_docs),
                    'features': doc_matrix.shape[1],
                    'files_loaded': files_found
                }
            }
            
        except Exception as e:
            print(f"Error inicializando TF-IDF system: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def process_expert_guided_query(self, query: str, classification_result) -> Dict[str, Any]:
        """Procesa consultas que deben ser manejadas por el sistema experto."""
        if not self.themes_data or 'themes' not in self.themes_data:
            return {
                'success': False,
                'error': 'Datos de temas expertos no disponibles'
            }
        
        # Buscar tema más relevante
        suggested_themes = classification_result.theme_suggestions
        
        if not suggested_themes:
            # Fallback: mostrar todos los temas disponibles
            available_themes = list(self.themes_data['themes'].keys())
            return {
                'success': True,
                'type': 'theme_selection',
                'available_themes': available_themes,
                'themes_data': self.themes_data['themes'],
                'query': query,
                'reasoning': classification_result.reasoning
            }
        
        # Obtener el primer tema sugerido
        primary_theme = suggested_themes[0]
        theme_data = self.themes_data['themes'].get(primary_theme, {})
        
        if not theme_data:
            return {
                'success': False,
                'error': f'Tema {primary_theme} no encontrado'
            }
        
        # Buscar pregunta más similar en el tema
        questions = theme_data.get('questions', [])
        best_match = self.find_best_question_match(query, questions)
        
        return {
            'success': True,
            'type': 'expert_response',
            'theme_key': primary_theme,
            'theme_title': theme_data.get('title', primary_theme),
            'best_match': best_match,
            'all_questions': questions,
            'reasoning': classification_result.reasoning
        }
    
    def find_best_question_match(self, query: str, questions: List[Dict]) -> Optional[Dict]:
        """Encuentra la pregunta experta más similar a la consulta."""
        if not questions:
            return None
        
        query_lower = query.lower()
        best_score = 0.0
        best_question = None
        
        for question in questions:
            question_text = question.get('question', '').lower()
            keywords = [kw.lower() for kw in question.get('keywords', [])]
            
            # Calcular similitud simple basada en palabras compartidas
            query_words = set(query_lower.split())
            question_words = set(question_text.split())
            keyword_words = set(keywords)
            
            # Similitud Jaccard con peso para keywords
            if question_words:
                jaccard_score = len(query_words.intersection(question_words)) / len(query_words.union(question_words))
                keyword_bonus = len(query_words.intersection(keyword_words)) * 0.2
                
                total_score = jaccard_score + keyword_bonus
                
                if total_score > best_score:
                    best_score = total_score
                    best_question = question
        
        return best_question if best_score > 0.1 else None
    
    def process_rag_direct_query(self, query: str, top_k: int = 5, strategy: str = "adaptive") -> Dict[str, Any]:
        """Procesa consultas que requieren el sistema RAG completo."""
        if not self.rag_components:
            return {
                'success': False,
                'error': 'Sistema RAG completo no disponible. Verifique GEMINI_API_KEY y dependencias.'
            }
        
        try:
            start_time = time.time()
            
            # Convertir string strategy a enum
            try:
                strategy_enum = RetrievalStrategy(strategy)
            except ValueError:
                print(f"Warning: Unknown strategy '{strategy}', using ADAPTIVE")
                strategy_enum = RetrievalStrategy.ADAPTIVE
            
            print(f"RAG: Using strategy {strategy_enum.value} with top_k={top_k}")
            
            # Recuperar documentos
            retrieval_result = self.rag_components['retriever'].retrieve(
                query.strip(),
                top_k=top_k,
                strategy=strategy_enum,
            )
            
            print(f"RAG: Retrieved {len(retrieval_result.documents)} documents, generating with Gemini...")
            
            # Generar respuesta
            response_text = self.rag_components['generator'].generate(
                query.strip(),
                retrieval_result.documents,
            )
            
            print(f"RAG: Gemini response generated successfully")
            
            elapsed_ms = (time.time() - start_time) * 1000
            
            # Extraer fuentes
            sources = []
            for doc, _score in retrieval_result.documents:
                titulo = doc.get("titulo_articulo") or ""
                numero = doc.get("numero_articulo") or ""
                norma = doc.get("norma_origen") or ""
                
                if titulo or numero:
                    identifier = f"{norma}:{numero}" if numero else f"{norma}:{titulo}"
                else:
                    identifier = norma or doc.get("id", "desconocido")
                
                sources.append(identifier)
            
            return {
                'success': True,
                'type': 'rag_response',
                'response_text': response_text,
                'sources': sources,
                'documents': retrieval_result.documents,
                'strategy_used': retrieval_result.strategy_used,
                'processing_time_ms': elapsed_ms,
                'cache_hit': retrieval_result.cache_hit
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Error en sistema RAG: {e}'
            }
    
    def process_text_search_query(self, query: str, top_n: int = 5) -> Dict[str, Any]:
        """Procesa consultas con búsqueda directa TF-IDF."""
        if not self.tfidf_system:
            return {
                'success': False,
                'error': 'Sistema de búsqueda TF-IDF no disponible'
            }
        
        try:
            vectorizer = self.tfidf_system['vectorizer']
            doc_matrix = self.tfidf_system['doc_matrix']
            segments = self.tfidf_system['segments']
            cosine_similarity = self.tfidf_system['cosine_similarity']
            np = self.tfidf_system['np']
            
            # Transformar consulta
            query_vec = vectorizer.transform([query])
            
            # Calcular similitud
            similarities = cosine_similarity(query_vec, doc_matrix)[0]
            
            # Obtener top resultados
            top_indices = np.argsort(similarities)[::-1][:top_n]
            
            results = []
            for idx in top_indices:
                score = float(similarities[idx])
                if score <= 0.0:
                    continue
                
                segment = segments[idx]
                results.append({
                    'segment': segment,
                    'score': score,
                    'formatted': self.format_segment_for_display(segment)
                })
            
            return {
                'success': True,
                'type': 'text_search',
                'results': results,
                'total_found': len(results)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Error en búsqueda TF-IDF: {e}'
            }
    
    def format_segment_for_display(self, segment: Dict[str, str]) -> str:
        """Formatea un segmento para mostrar con cita."""
        art = segment.get("numero_articulo", "").strip()
        norma = segment.get("norma_origen", "").strip()
        title = segment.get("titulo_articulo", "").strip()
        text = segment.get("texto_completo", "").strip()
        
        citation = f"**{norma} – Art. {art}"
        if title:
            citation += f" {title}"
        citation += "**"
        
        return f"{citation}\n\n{text}"
    
    def process_query(self, query: str, top_k: int = 5, strategy: str = "adaptive") -> Dict[str, Any]:
        """Método principal que procesa cualquier consulta."""
        start_time = time.time()
        
        if not query or len(query.strip()) < 3:
            return {
                'success': False,
                'error': 'Consulta muy corta o vacía'
            }
        
        # Clasificar intención
        classification_start = time.time()
        classification_result = self.intent_classifier.classify_query(query)
        classification_time = (time.time() - classification_start) * 1000
        
        # Rutear según intención
        processing_start = time.time()
        if classification_result.intent == QueryIntent.EXPERT_GUIDED:
            result = self.process_expert_guided_query(query, classification_result)
        elif classification_result.intent == QueryIntent.RAG_DIRECT:
            result = self.process_rag_direct_query(query, top_k=top_k, strategy=strategy)
        elif classification_result.intent == QueryIntent.TEXT_SEARCH:
            result = self.process_text_search_query(query, top_n=top_k)
        else:  # AMBIGUOUS
            result = {
                'success': True,
                'type': 'ambiguous',
                'suggestions': self.intent_classifier.get_theme_suggestions(query),
                'reasoning': classification_result.reasoning
            }
        
        processing_time = (time.time() - processing_start) * 1000
        total_time = (time.time() - start_time) * 1000
        
        # Añadir información de clasificación y métricas
        result['classification'] = {
            'intent': classification_result.intent.value,
            'confidence': classification_result.confidence,
            'reasoning': classification_result.reasoning,
            'keywords_found': classification_result.keywords_found,
            'legal_refs_found': classification_result.legal_refs_found
        }
        
        # Añadir métricas de performance
        result['performance'] = {
            'total_time_ms': round(total_time, 1),
            'classification_time_ms': round(classification_time, 1),
            'processing_time_ms': round(processing_time, 1)
        }
        
        # Log básico para debug
        print(f"Query processed: {classification_result.intent.value} in {total_time:.1f}ms")
        
        return result


@st.cache_resource(show_spinner=False)
def initialize_rag_components_cached() -> Tuple:
    """Inicializa y devuelve (retriever, generator, session_manager) - COMO EN EL BACKUP."""
    # Cargar segmentos de ambas normas
    data_files = [
        str(CURRENT_DIR / "optimized_default" / "optimized_salida_ley32185_.jsonl"),
        str(CURRENT_DIR / "optimized_default" / "optimized_salida_dl1440_.jsonl"),
    ]
    segments: List[Dict] = load_segments(data_files)

    # Crear retriever híbrido
    retriever = create_hybrid_retriever(
        segments=segments,
        default_strategy="adaptive",
        cache_enabled=True,
        final_top_k=5,
    )

    # Crear generador optimizado basado en Gemini - DETAILED para respuestas completas
    api_key = os.getenv("GEMINI_API_KEY", "")
    generator = create_gemini_generator(
        api_key=api_key,
        strategy="structured",  # Igual que backup, pero con prompt mejorado
        cache_enabled=True,
        enable_fallback=True,
        temperature=0.3,  # Temperatura baja para consistencia
        max_output_tokens=8192  # Aumentado para respuestas completas como backup
    )

    # Crear gestor de sesiones
    sessions_dir = str(CURRENT_DIR / "data" / "sessions")
    session_manager = create_session_manager(
        sessions_dir=sessions_dir,
        enable_context_tracking=True,
    )
    return retriever, generator, session_manager

@st.cache_resource(show_spinner=False)
def initialize_hybrid_system() -> HybridRAGSystem:
    """Inicializa el sistema híbrido (función cacheada)."""
    return HybridRAGSystem()


def extract_sources_backup_style(documents: List[Tuple[Dict, float]]) -> List[str]:
    """Obtiene una lista de identificadores de fuente - IGUAL QUE EL BACKUP."""
    sources: List[str] = []
    for doc, _score in documents:
        titulo = doc.get("titulo_articulo") or ""
        numero = doc.get("numero_articulo") or ""
        norma = doc.get("norma_origen") or ""
        identifier = ""
        if titulo or numero:
            identifier = f"{norma}:{numero}" if numero else f"{norma}:{titulo}"
        else:
            identifier = norma or doc.get("id", "desconocido")
        sources.append(identifier)
    return sources

def process_rag_direct_backup_style(query: str, top_k: int = 5, strategy: str = "adaptive"):
    """Procesa una consulta RAG exactamente como en el backup - SIN CLASIFICADOR."""
    if not RAG_AVAILABLE:
        st.error("Sistema RAG no disponible. Verifique GEMINI_API_KEY y dependencias.")
        return

    try:
        # Obtener componentes cacheados como en el backup
        retriever, generator, session_manager = initialize_rag_components_cached()
        
        # Convertir string strategy a enum
        try:
            strategy_enum = RetrievalStrategy(strategy)
        except ValueError:
            print(f"Warning: Unknown strategy '{strategy}', using ADAPTIVE")
            strategy_enum = RetrievalStrategy.ADAPTIVE

        print(f"RAG BACKUP STYLE: Using strategy {strategy_enum.value} with top_k={top_k}")

        start_time = time.time()
        
        # Recuperar documentos - IGUAL QUE BACKUP
        retrieval_result = retriever.retrieve(
            query.strip(),
            top_k=top_k,
            strategy=strategy_enum,
        )
        
        print(f"RAG BACKUP STYLE: Retrieved {len(retrieval_result.documents)} documents, generating with Gemini...")
        
        # Generar respuesta - IGUAL QUE BACKUP
        response_text = generator.generate(
            query.strip(),
            retrieval_result.documents,
        )
        
        print(f"RAG BACKUP STYLE: Gemini response generated successfully")
        
        elapsed_ms = (time.time() - start_time) * 1000

        # Extraer fuentes - IGUAL QUE BACKUP
        sources = extract_sources_backup_style(retrieval_result.documents)

        # Mostrar resultados - IGUAL QUE BACKUP
        st.subheader("📝 Respuesta")
        st.markdown(response_text)

        # Métricas - MEJORADO
        cols = st.columns(5)
        cols[0].metric("Estrategia", retrieval_result.strategy_used.value if hasattr(retrieval_result.strategy_used, 'value') else str(retrieval_result.strategy_used))
        cols[1].metric("Documentos", len(retrieval_result.documents))
        cols[2].metric("Tiempo total", f"{elapsed_ms:.0f}ms")
        cols[3].metric("Cache hit", "Sí" if retrieval_result.cache_hit else "No")
        cols[4].metric("Tiempo retrieval", f"{retrieval_result.processing_time_ms:.0f}ms")

        # Fuentes
        st.markdown("**Fuentes:**")
        if sources:
            st.write(", ".join(sources))
        else:
            st.write("No se detectaron fuentes específicas")

        # Session management (opcional)
        try:
            norms_used = [doc.get("norma_origen", "") for doc, _ in retrieval_result.documents]
            session_id = getattr(st.session_state, 'session_id', 'default')
            session_manager.add_query_to_session(
                session_id=session_id,
                query_text=query.strip(),
                response_text=response_text,
                processing_time_ms=retrieval_result.processing_time_ms,
                norms_used=norms_used,
                documents_retrieved=len(retrieval_result.documents),
            )
        except Exception:
            # Continuar aunque la sesión no esté disponible
            pass

    except Exception as e:
        st.error(f"Error en RAG backup style: {e}")
        print(f"Error en RAG backup style: {e}")
        import traceback
        traceback.print_exc()

def render_expert_response(result: Dict[str, Any]) -> None:
    """Renderiza respuesta del sistema experto."""
    st.subheader(f"📚 {result['theme_title']}")
    
    best_match = result.get('best_match')
    if best_match:
        st.markdown(f"**Pregunta encontrada:** {best_match['question']}")
        st.markdown("**Respuesta:**")
        st.markdown(best_match['answer'])
        
        # Mostrar referencias legales si las hay
        if best_match.get('legal_refs'):
            st.markdown("**Referencias legales:**")
            st.write(", ".join(best_match['legal_refs']))
    else:
        st.info("No se encontró una respuesta específica. Aquí están las preguntas disponibles para este tema:")
        
        questions = result.get('all_questions', [])
        for i, question in enumerate(questions, 1):
            with st.expander(f"Pregunta {i}: {question.get('question', '')}"):
                st.markdown(question.get('answer', ''))


def render_rag_response(result: Dict[str, Any]) -> None:
    """Renderiza respuesta del sistema RAG completo."""
    st.subheader("🤖 Respuesta RAG")
    st.markdown(result['response_text'])
    
    # Métricas
    cols = st.columns(4)
    cols[0].metric("Estrategia", result['strategy_used'].value if hasattr(result['strategy_used'], 'value') else str(result['strategy_used']))
    cols[1].metric("Documentos", len(result['documents']))
    cols[2].metric("Tiempo (ms)", f"{result['processing_time_ms']:.0f}")
    cols[3].metric("Cache", "Sí" if result['cache_hit'] else "No")
    
    # Fuentes
    st.markdown("**Fuentes:**")
    if result['sources']:
        st.write(", ".join(result['sources']))
    else:
        st.write("No se detectaron fuentes específicas")


def render_text_search_response(result: Dict[str, Any]) -> None:
    """Renderiza respuesta de búsqueda textual."""
    st.subheader(f"🔍 Búsqueda textual ({result['total_found']} resultados)")
    
    for i, item in enumerate(result['results'], 1):
        with st.expander(f"Resultado {i} (Score: {item['score']:.3f})"):
            st.markdown(item['formatted'])


def reset_session():
    """Restablece las variables de estado a sus valores iniciales."""
    st.session_state.mode_state = "await_query"
    st.session_state.selected_theme = None
    st.session_state.selected_question = None
    st.session_state.navigation_path = []

def show_system_status():
    """Muestra el estado de los componentes del sistema."""
    hybrid_system = initialize_hybrid_system()
    
    st.header("⚙️ Estado del sistema")
    
    # Verificar componentes disponibles
    rag_status = "✅" if hybrid_system.rag_components else "❌"
    expert_status = "✅" if hybrid_system.themes_data else "❌"
    
    st.markdown(f"**Sistema RAG completo:** {rag_status}")
    st.markdown(f"**Temas expertos:** {expert_status}")
    
    # Estado TF-IDF con lazy loading
    tfidf_cached = hasattr(hybrid_system, '_tfidf_system_cache') and hybrid_system._tfidf_system_cache is not None
    if tfidf_cached:
        tfidf_stats = hybrid_system._tfidf_system_cache.get('stats', {})
        st.markdown(f"**Búsqueda TF-IDF:** ✅ Cargado")
        
        if tfidf_stats:
            st.caption(f"📄 {tfidf_stats.get('total_segments', 0)} segmentos")
            st.caption(f"🔤 {tfidf_stats.get('features', 0)} características")
            files_loaded = tfidf_stats.get('files_loaded', [])
            if files_loaded:
                st.caption(f"📁 Archivos: {', '.join(files_loaded)}")
    else:
        st.markdown(f"**Búsqueda TF-IDF:** ⏳ Lazy loading")
        st.caption("Se cargará cuando se necesite")
    
    # Información de temas expertos
    if hybrid_system.themes_data and 'themes' in hybrid_system.themes_data:
        themes_count = len(hybrid_system.themes_data['themes'])
        total_questions = sum(len(theme.get('questions', [])) for theme in hybrid_system.themes_data['themes'].values())
        st.caption(f"📚 {themes_count} temas, {total_questions} preguntas")
    
    # Estado de API
    if not hybrid_system.rag_components:
        st.warning("⚠️ Para RAG completo, configure GEMINI_API_KEY")
    else:
        st.success("🤖 Sistema híbrido completamente operativo")
        st.info("💡 Routing automático de consultas habilitado")
        
        # Métricas del retriever RAG si está disponible
        try:
            retriever = hybrid_system.rag_components['retriever']
            metrics = retriever.get_metrics()
            
            st.markdown("---")
            st.subheader("📊 Métricas RAG")
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Consultas RAG", metrics.get('total_retrievals', 0))
                st.metric("Tiempo promedio", f"{metrics.get('avg_processing_time_ms', 0):.0f}ms")
            
            with col2:
                cache_rate = metrics.get('cache_hit_rate', 0)
                st.metric("Cache hit rate", f"{cache_rate:.1%}")
                
        except Exception as e:
            # Si no hay métricas disponibles, continuar silenciosamente
            pass

def process_query(query: str, top_k: int = 5, strategy: str = "adaptive"):
    """Procesa una consulta usando el sistema híbrido."""
    hybrid_system = initialize_hybrid_system()
    
    with st.spinner("Procesando consulta..."):
        result = hybrid_system.process_query(query.strip(), top_k=top_k, strategy=strategy)
    
    # Mostrar métricas de performance
    performance = result.get('performance', {})
    if performance:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Tiempo Total", f"{performance.get('total_time_ms', 0):.1f}ms")
        with col2:
            st.metric("Clasificación", f"{performance.get('classification_time_ms', 0):.1f}ms") 
        with col3:
            st.metric("Procesamiento", f"{performance.get('processing_time_ms', 0):.1f}ms")
    
    # Mostrar información de clasificación
    classification = result.get('classification', {})
    intent = classification.get('intent', 'unknown')
    confidence = classification.get('confidence', 0)
    reasoning = classification.get('reasoning', '')
    
    with st.expander(f"Clasificación: {intent} (confianza: {confidence:.2f})"):
        st.write(f"**Razonamiento:** {reasoning}")
        if classification.get('keywords_found'):
            st.write(f"**Keywords encontrados:** {', '.join(classification['keywords_found'])}")
        if classification.get('legal_refs_found'):
            st.write(f"**Referencias legales:** {', '.join(classification['legal_refs_found'])}")
    
    st.markdown("---")
    
    # Renderizar respuesta según tipo
    if not result.get('success'):
        st.error(f"Error: {result.get('error', 'Error desconocido')}")
    
    elif result.get('type') == 'expert_response':
        render_expert_response(result)
    
    elif result.get('type') == 'rag_response':
        render_rag_response(result)
    
    elif result.get('type') == 'text_search':
        render_text_search_response(result)
    
    elif result.get('type') == 'theme_selection':
        st.subheader("Selecciona un tema")
        st.write("No se pudo determinar el tema específico. Elige el más relevante:")
        
        available_themes = result.get('available_themes', [])
        themes_data = result.get('themes_data', {})
        
        for theme_key in available_themes:
            theme_info = themes_data.get(theme_key, {})
            theme_title = theme_info.get('title', theme_key)
            
            if st.button(f"{theme_title}", key=f"theme_{theme_key}"):
                # Mostrar preguntas del tema
                questions = theme_info.get('questions', [])
                st.markdown(f"### {theme_title}")
                for i, question in enumerate(questions, 1):
                    with st.expander(f"{question.get('question', '')}"):
                        st.markdown(question.get('answer', ''))
    
    elif result.get('type') == 'ambiguous':
        st.subheader("Consulta ambigua")
        st.write("No se pudo determinar la mejor forma de responder. Sugerencias:")
        
        suggestions = result.get('suggestions', [])
        if suggestions:
            for suggestion in suggestions:
                st.markdown(f"**{suggestion['theme_title']}** (similitud: {suggestion['similarity_score']:.2f})")
                if suggestion.get('keywords_matched'):
                    st.write(f"Keywords relacionados: {', '.join(suggestion['keywords_matched'])}")
        else:
            st.info("Intenta ser más específico en tu consulta o usa referencias legales (ej: artículo 6, DL 1440).")

def show_direct_mode():
    """Muestra la interfaz de modo directo con campo libre."""
    st.header("Modo Directo - Consulta Libre")
    st.markdown("""
    Escribe tu consulta y el sistema detectará automáticamente el mejor método 
    para responder: navegación experta, RAG completo o búsqueda textual.
    """)
    
    # Selector de modo de procesamiento
    processing_mode = st.radio(
        "Modo de procesamiento",
        options=["🤖 Híbrido (con clasificador)", "⚡ RAG Directo (sin clasificador)"],
        index=0,
        help=(
            "**Híbrido:** Clasifica automáticamente la consulta y usa el mejor método.\n\n"
            "**RAG Directo:** Usa siempre el sistema RAG completo, como en el backup original."
        )
    )
    
    # Configuraciones avanzadas para RAG
    with st.expander("🔧 Configuración Avanzada (RAG)", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            top_k = st.slider("Resultados Top‑K", min_value=1, max_value=10, value=5, step=1,
                            help="Número de documentos a recuperar para generar la respuesta")
        
        with col2:
            strategy = st.selectbox(
                "Estrategia de recuperación",
                options=[
                    RetrievalStrategy.ADAPTIVE.value,
                    RetrievalStrategy.HYBRID_BALANCED.value,
                    RetrievalStrategy.HYBRID_SEMANTIC.value,
                    RetrievalStrategy.HYBRID_KEYWORD.value,
                    RetrievalStrategy.BM25_ONLY.value,
                    RetrievalStrategy.VECTOR_ONLY.value,
                ],
                index=0,
                help="Estrategia para recuperar documentos relevantes"
            )
    
    query = st.text_input(
        "Escribe tu consulta",
        placeholder="Ejemplo: ¿Cómo se aplican los principios del DL1440 en el presupuesto 2025?",
        help="El sistema detectará automáticamente el mejor método para responder tu consulta."
    )
    
    if st.button("Consultar", type="primary"):
        if query.strip():
            # Decidir qué método usar
            if "RAG Directo" in processing_mode:
                # Usar RAG directo sin clasificador (como backup)
                process_rag_direct_backup_style(query.strip(), top_k=top_k, strategy=strategy)
            else:
                # Usar sistema híbrido con clasificador
                process_query(query.strip(), top_k=top_k, strategy=strategy)
        else:
            st.warning("Por favor, ingresa una consulta.")

def show_guided_mode():
    """Muestra la interfaz de modo guiado con botones de temas."""
    st.header("Modo Guiado - Navegación por Temas")
    st.markdown("""
    Explora los temas organizados con respuestas expertas estructuradas.
    Selecciona un tema para ver las preguntas disponibles.
    """)
    
    # Inicializar estado para modo guiado si no existe
    if "mode_state" not in st.session_state:
        reset_session()
    
    # Navegar según el estado actual
    if st.session_state.mode_state == "await_query":
        show_theme_selection()
    elif st.session_state.mode_state == "show_questions":
        show_question_selection()
    elif st.session_state.mode_state == "show_answer":
        show_expert_answer()
    else:
        reset_session()
        show_theme_selection()

def show_theme_selection():
    """Muestra los botones de selección de temas."""
    try:
        # Cargar temas
        themes_path = Path(__file__).parent / "temas_parsed.json"
        with open(themes_path, 'r', encoding='utf-8') as f:
            themes_data = json.load(f)
        
        st.subheader("Selecciona un tema")
        
        # Crear botones para cada tema
        themes = themes_data['themes']
        cols = st.columns(len(themes))
        
        for idx, (theme_key, theme_info) in enumerate(themes.items()):
            with cols[idx]:
                if st.button(
                    theme_info['title'], 
                    key=f"theme_{theme_key}",
                    use_container_width=True
                ):
                    st.session_state.selected_theme = theme_key
                    st.session_state.mode_state = "show_questions"
                    st.rerun()
                    
    except Exception as e:
        st.error(f"Error cargando temas: {e}")

def show_question_selection():
    """Muestra las preguntas disponibles para el tema seleccionado."""
    try:
        # Cargar temas
        themes_path = Path(__file__).parent / "temas_parsed.json"
        with open(themes_path, 'r', encoding='utf-8') as f:
            themes_data = json.load(f)
        
        theme_key = st.session_state.selected_theme
        theme_data = themes_data['themes'][theme_key]
        
        # Mostrar título del tema
        st.subheader(f"Tema: {theme_data['title']}")
        
        # Mostrar preguntas
        questions = theme_data['questions']
        question_labels = [q['question'] for q in questions]
        
        selected_question = st.radio(
            "Selecciona una pregunta:",
            question_labels,
            key=f"question_select_{theme_key}"
        )
        
        if selected_question:
            selected_idx = question_labels.index(selected_question)
            if st.button("Ver respuesta", type="primary"):
                st.session_state.selected_question = selected_idx
                st.session_state.mode_state = "show_answer"
                st.rerun()
        
        # Botón para volver
        if st.button("← Volver a temas"):
            st.session_state.mode_state = "await_query"
            st.session_state.selected_theme = None
            st.rerun()
            
    except Exception as e:
        st.error(f"Error cargando preguntas: {e}")

def show_expert_answer():
    """Muestra la respuesta experta seleccionada."""
    try:
        # Cargar temas
        themes_path = Path(__file__).parent / "temas_parsed.json"
        with open(themes_path, 'r', encoding='utf-8') as f:
            themes_data = json.load(f)
        
        theme_key = st.session_state.selected_theme
        question_idx = st.session_state.selected_question
        
        theme_data = themes_data['themes'][theme_key]
        question_data = theme_data['questions'][question_idx]
        
        # Mostrar pregunta y respuesta
        st.subheader("Pregunta")
        st.markdown(f"**{question_data['question']}**")
        
        st.subheader("Respuesta")
        st.markdown(question_data['answer'])
        
        # Mostrar referencias legales si existen
        if question_data.get('legal_refs'):
            st.subheader("Referencias Legales")
            for ref in question_data['legal_refs']:
                st.markdown(f"- {ref}")
        
        # Botones de navegación
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("← Volver a preguntas"):
                st.session_state.mode_state = "show_questions"
                st.session_state.selected_question = None
                st.rerun()
        with col2:
            if st.button("Nueva consulta"):
                reset_session()
                st.rerun()
        with col3:
            if st.button("Más detalles (RAG)"):
                # Procesar la pregunta a través del sistema RAG con configuración variada para evitar cache
                import random
                strategies = ["adaptive", "hybrid_balanced", "hybrid_semantic"]
                strategy = random.choice(strategies)
                top_k = random.choice([4, 5, 6])  # Variar ligeramente para evitar cache hits
                
                # Añadir contexto único para evitar respuestas idénticas
                enhanced_question = f"{question_data['question']} (contexto: modo guiado - {theme_data['title']})"
                process_query(enhanced_question, top_k=top_k, strategy=strategy)
                
    except Exception as e:
        st.error(f"Error mostrando respuesta: {e}")

def main():
    """Función principal de la aplicación."""
    st.set_page_config(
        page_title="Sistema RAG Híbrido",
        page_icon="🤖", 
        layout="wide"
    )
    
    st.title("🤖 Sistema RAG Híbrido")
    st.markdown("""
    Sistema inteligente que combina navegación experta, RAG completo y búsqueda textual 
    para proporcionar las mejores respuestas sobre normas presupuestarias.
    """)
    
    # Mostrar estado del sistema en la barra lateral
    with st.sidebar:
        show_system_status()
    
    # Selector de modo en la barra lateral
    mode = st.sidebar.radio(
        "Modo de consulta",
        options=["Modo Directo", "Modo Guiado"],
        index=0,
        help=(
            "**Modo Directo:** Campo libre con clasificación automática de intenciones.\n\n"
            "**Modo Guiado:** Navegación estructurada por temas con respuestas expertas."
        )
    )
    
    # Ejecutar el modo seleccionado
    if mode == "Modo Directo":
        show_direct_mode()
    else:
        show_guided_mode()


if __name__ == "__main__":
    main()