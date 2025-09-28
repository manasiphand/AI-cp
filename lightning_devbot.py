import streamlit as st
import os
import json
import time
import re
from datetime import datetime
from dotenv import load_dotenv

# Lightweight imports only
try:
    from langchain_community.document_loaders import TextLoader
    from langchain_community.vectorstores import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings
except ImportError:
    from langchain.document_loaders import TextLoader
    from langchain.vectorstores import Chroma
    from langchain.embeddings import HuggingFaceEmbeddings

from langchain.text_splitter import RecursiveCharacterTextSplitter
import tempfile
import shutil
import hashlib

class LightningDevBot:
    def __init__(self):
        # Fast, lightweight embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        self.vector_store = None
        self.documents = []  # Store for instant keyword search
        
        # Document processing stats
        self.doc_stats = {
            "total_docs": 0,
            "total_chunks": 0,
            "last_updated": None,
            "sources": []
        }
    
    def generate_doc_id(self, content):
        return hashlib.md5(content.encode()).hexdigest()[:8]
    
    def process_documents(self, uploaded_files, chunk_size=800, chunk_overlap=150):
        """Process documents and store for instant search"""
        temp_dir = tempfile.mkdtemp()
        all_documents = []
        
        try:
            # Save uploaded files
            for file in uploaded_files:
                file_path = os.path.join(temp_dir, file.name)
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
            
            # Text splitter
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n## ", "\n### ", "\n\n", "\n- ", "\n", ". ", " "]
            )
            
            # Load documents
            for file in uploaded_files:
                file_path = os.path.join(temp_dir, file.name)
                try:
                    loader = TextLoader(file_path, encoding='utf-8')
                    docs = loader.load()
                    
                    for doc in docs:
                        doc.metadata.update({
                            "filename": file.name,
                            "file_type": file.name.split('.')[-1] if '.' in file.name else 'txt',
                            "upload_time": datetime.now().isoformat(),
                            "doc_id": self.generate_doc_id(doc.page_content)
                        })
                    
                    all_documents.extend(docs)
                except Exception as e:
                    st.warning(f"Could not process {file.name}: {str(e)}")
            
            if not all_documents:
                return 0
            
            splits = text_splitter.split_documents(all_documents)
            
            # Store documents for instant search
            self.documents = splits
            
            # Create embeddings with progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            status_text.text("🔄 Processing documents...")
            
            try:
                self.vector_store = Chroma.from_documents(
                    documents=splits,
                    embedding=self.embeddings,
                    persist_directory="./chroma_db_lightning"
                )
                progress_bar.progress(1.0)
                status_text.text("✅ Ready for lightning-fast responses!")
            except Exception as e:
                st.warning(f"Vector search unavailable, using keyword search: {str(e)}")
                progress_bar.progress(1.0)
                status_text.text("✅ Ready with keyword search!")
            
            # Update stats
            self.doc_stats.update({
                "total_docs": len(all_documents),
                "total_chunks": len(splits),
                "last_updated": datetime.now().isoformat(),
                "sources": [f.name for f in uploaded_files]
            })
            
            time.sleep(1)
            progress_bar.empty()
            status_text.empty()
            
            return len(splits)
            
        finally:
            shutil.rmtree(temp_dir)
    
    def keyword_search(self, question, k=3):
        """Fast keyword-based search"""
        question_words = set(question.lower().split())
        scored_docs = []
        
        for doc in self.documents:
            content_words = set(doc.page_content.lower().split())
            
            # Calculate relevance score
            exact_matches = len(question_words & content_words)
            partial_matches = sum(1 for qw in question_words 
                                for cw in content_words if qw in cw or cw in qw)
            
            score = exact_matches * 2 + partial_matches
            
            if score > 0:
                scored_docs.append((doc, score))
        
        # Return top k documents
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored_docs[:k]]
    
    def find_relevant_docs(self, question, k=3):
        """Find relevant docs using vector search or keyword fallback"""
        try:
            if self.vector_store:
                return self.vector_store.similarity_search(question, k=k)
        except:
            pass
        
        # Fallback to keyword search
        return self.keyword_search(question, k)
    
    def ask(self, question):
        """Generate instant responses - no AI model needed!"""
        if not self.documents:
            return {
                "answer": "Please upload some documentation files first! 📁",
                "sources": [],
                "confidence": 0,
                "response_time": 0
            }
        
        start_time = time.time()
        
        # Find relevant documents instantly
        relevant_docs = self.find_relevant_docs(question, k=4)
        
        # Generate instant response using patterns
        response = self.generate_smart_response(question, relevant_docs)
        
        response_time = time.time() - start_time
        
        # Prepare sources
        sources = []
        for doc in relevant_docs[:3]:
            sources.append({
                "content": (doc.page_content[:250] + "...") if len(doc.page_content) > 250 else doc.page_content,
                "filename": doc.metadata.get("filename", "Unknown"),
                "file_type": doc.metadata.get("file_type", "txt")
            })
        
        confidence = min(len(relevant_docs) * 0.25 + 0.25, 1.0) if relevant_docs else 0.1
        
        return {
            "answer": response,
            "sources": sources,
            "confidence": confidence,
            "response_time": round(response_time, 3)
        }
    
    def generate_smart_response(self, question, relevant_docs):
        """Generate intelligent responses based on document content and patterns"""
        if not relevant_docs:
            return "I couldn't find relevant information in your uploaded documents. Try uploading more documentation files or rephrase your question."
        
        # Combine document content
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        question_lower = question.lower()
        context_lower = context.lower()
        
        # Installation questions
        if any(word in question_lower for word in ["install", "setup", "dependency", "requirement"]):
            return self.handle_installation_question(question, context, context_lower)
        
        # Testing questions
        elif any(word in question_lower for word in ["test", "testing"]):
            return self.handle_testing_question(question, context, context_lower)
        
        # Running/starting questions
        elif any(word in question_lower for word in ["run", "start", "execute", "launch"]):
            return self.handle_running_question(question, context, context_lower)
        
        # Configuration questions
        elif any(word in question_lower for word in ["config", "environment", "variable", "setting"]):
            return self.handle_config_question(question, context, context_lower)
        
        # Error/troubleshooting questions
        elif any(word in question_lower for word in ["error", "problem", "issue", "troubleshoot", "fix"]):
            return self.handle_troubleshooting_question(question, context, context_lower)
        
        # General questions
        else:
            return self.handle_general_question(question, context)
    
    def handle_installation_question(self, question, context, context_lower):
        # Look for specific installation commands
        pip_matches = re.findall(r'pip install[^\n\r]*', context, re.IGNORECASE)
        npm_matches = re.findall(r'npm install[^\n\r]*', context, re.IGNORECASE)
        
        response = "## 🔧 Installation Instructions\n\n"
        
        if pip_matches:
            response += "**Python Dependencies:**\n```bash\n"
            for match in pip_matches[:3]:  # Show top 3 matches
                response += f"{match.strip()}\n"
            response += "```\n\n"
        
        if npm_matches:
            response += "**Node.js Dependencies:**\n```bash\n"
            for match in npm_matches[:3]:
                response += f"{match.strip()}\n"
            response += "```\n\n"
        
        if "requirements.txt" in context_lower:
            response += "**Using Requirements File:**\n```bash\npip install -r requirements.txt\n```\n\n"
        
        if "package.json" in context_lower:
            response += "**Node.js Package Installation:**\n```bash\nnpm install\n```\n\n"
        
        # Add any additional setup steps found
        setup_lines = [line.strip() for line in context.split('\n') 
                      if any(word in line.lower() for word in ['setup', 'configure', 'create']) 
                      and len(line.strip()) > 10]
        
        if setup_lines:
            response += "**Additional Setup Steps:**\n"
            for line in setup_lines[:3]:
                response += f"• {line}\n"
        
        if len(response) == len("## 🔧 Installation Instructions\n\n"):
            response += "Check your documentation for specific installation commands. Look for:\n• pip install commands\n• npm install commands\n• requirements.txt or package.json files"
        
        return response
    
    def handle_testing_question(self, question, context, context_lower):
        response = "## 🧪 Testing Instructions\n\n"
        
        test_commands = []
        
        # Find test-related commands
        if "pytest" in context_lower:
            test_commands.append("pytest")
            test_commands.append("pytest -v  # verbose output")
            test_commands.append("pytest tests/  # run specific directory")
        
        if "npm test" in context_lower:
            test_commands.append("npm test")
        
        if "python -m unittest" in context_lower:
            test_commands.append("python -m unittest")
            test_commands.append("python -m unittest discover")
        
        if "python -m pytest" in context_lower:
            test_commands.append("python -m pytest")
        
        if test_commands:
            response += "**Test Commands:**\n```bash\n"
            for cmd in test_commands[:4]:
                response += f"{cmd}\n"
            response += "```\n\n"
        
        # Look for test-related information
        test_lines = [line.strip() for line in context.split('\n') 
                     if 'test' in line.lower() and len(line.strip()) > 15]
        
        if test_lines:
            response += "**From your documentation:**\n"
            for line in test_lines[:3]:
                response += f"• {line}\n"
        
        if len(response) == len("## 🧪 Testing Instructions\n\n"):
            response = "I found test-related information in your docs. Common test commands:\n\n• `pytest` for Python\n• `npm test` for Node.js\n• Check your documentation for specific test instructions"
        
        return response
    
    def handle_running_question(self, question, context, context_lower):
        response = "## 🚀 Running Instructions\n\n"
        
        run_commands = []
        
        # Find run commands
        python_files = re.findall(r'python\s+[\w\.]+\.py', context, re.IGNORECASE)
        if python_files:
            run_commands.extend(python_files[:3])
        
        if "streamlit run" in context_lower:
            streamlit_matches = re.findall(r'streamlit run[^\n\r]*', context, re.IGNORECASE)
            run_commands.extend(streamlit_matches[:2])
        
        if "flask run" in context_lower:
            run_commands.append("flask run")
        
        if "npm start" in context_lower:
            run_commands.append("npm start")
        
        if "manage.py runserver" in context_lower:
            run_commands.append("python manage.py runserver")
        
        if run_commands:
            response += "**Start Commands:**\n```bash\n"
            for cmd in run_commands[:4]:
                response += f"{cmd}\n"
            response += "```\n\n"
        
        # Look for port information
        ports = re.findall(r':(\d{4})', context)
        if ports:
            response += f"**Default Port:** {ports[0]}\n"
            response += f"**Access URL:** http://localhost:{ports[0]}\n\n"
        
        if len(response) == len("## 🚀 Running Instructions\n\n"):
            response = "Check your documentation for startup commands. Look for:\n• python app.py\n• npm start\n• flask run\n• streamlit run"
        
        return response
    
    def handle_config_question(self, question, context, context_lower):
        response = "## ⚙️ Configuration\n\n"
        
        # Find environment variables
        env_vars = re.findall(r'([A-Z][A-Z_]+)=', context)
        
        if env_vars:
            response += "**Environment Variables:**\n```bash\n"
            unique_vars = list(dict.fromkeys(env_vars))  # Remove duplicates
            for var in unique_vars[:8]:
                response += f"{var}=your_value_here\n"
            response += "```\n\n"
        
        if ".env" in context_lower:
            response += "**Environment File:**\nCreate a `.env` file in your project root with the required variables.\n\n"
        
        # Look for config files
        config_files = re.findall(r'[\w\-]+\.(?:json|yaml|yml|ini|cfg|conf)', context, re.IGNORECASE)
        if config_files:
            response += "**Configuration Files:**\n"
            unique_files = list(dict.fromkeys(config_files))[:5]
            for file in unique_files:
                response += f"• {file}\n"
            response += "\n"
        
        if len(response) == len("## ⚙️ Configuration\n\n"):
            response = "Configuration details should be in your documentation. Look for:\n• Environment variables\n• .env files\n• Configuration files (.json, .yaml, etc.)"
        
        return response
    
    def handle_troubleshooting_question(self, question, context, context_lower):
        response = "## 🔍 Troubleshooting\n\n"
        
        # Look for common issues and solutions
        error_patterns = [
            (r'error[:\s]+([^\n\r]+)', 'Common Errors'),
            (r'problem[:\s]+([^\n\r]+)', 'Known Problems'),
            (r'issue[:\s]+([^\n\r]+)', 'Issues'),
            (r'fix[:\s]+([^\n\r]+)', 'Fixes'),
        ]
        
        found_issues = []
        for pattern, category in error_patterns:
            matches = re.findall(pattern, context, re.IGNORECASE)
            for match in matches[:2]:
                if len(match.strip()) > 10:
                    found_issues.append(f"• {match.strip()}")
        
        if found_issues:
            response += "**From your documentation:**\n"
            response += "\n".join(found_issues[:5])
            response += "\n\n"
        
        response += "**General Troubleshooting Steps:**\n"
        response += "1. Check error messages in terminal/console\n"
        response += "2. Verify all dependencies are installed\n"
        response += "3. Ensure environment variables are set\n"
        response += "4. Check file permissions and paths\n"
        response += "5. Review documentation for specific issues\n"
        
        return response
    
    def handle_general_question(self, question, context):
        # Extract the most relevant parts of context
        lines = [line.strip() for line in context.split('\n') if len(line.strip()) > 20]
        relevant_lines = lines[:5]  # Top 5 most relevant lines
        
        response = f"## 📖 Information about: {question}\n\n"
        response += "**From your documentation:**\n\n"
        
        for i, line in enumerate(relevant_lines, 1):
            response += f"{i}. {line}\n\n"
        
        response += "*Check the source documents below for complete details.*"
        
        return response

def render_stats_dashboard():
    """Render document statistics"""
    if 'devbot' in st.session_state and st.session_state.devbot.doc_stats['total_docs'] > 0:
        stats = st.session_state.devbot.doc_stats
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📄 Documents", stats['total_docs'])
        with col2:
            st.metric("🧩 Chunks", stats['total_chunks'])
        with col3:
            st.metric("📚 Sources", len(stats.get('sources', [])))

def main():
    st.set_page_config(
        page_title="⚡ Lightning DevBot - Instant Responses", 
        page_icon="⚡", 
        layout="wide"
    )
    
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(90deg, #FF6B35 0%, #F7931E 100%);
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .lightning-badge {
        background: #FF6B35;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
        margin: 0.5rem 0;
    }
    .source-card {
        background: #fff3e0;
        padding: 0.8rem;
        border-radius: 6px;
        border-left: 4px solid #FF6B35;
        margin: 0.5rem 0;
    }
    .response-time {
        color: #FF6B35;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1 style="margin: 0;">⚡ Lightning DevBot</h1>
        <div class="lightning-badge">Instant Responses - No Waiting!</div>
        <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">
            Smart pattern matching • Lightning fast • No AI model delays
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Speed comparison
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("⚡ **Lightning Speed**\nResponses in < 0.1 seconds")
    with col2:
        st.info("🧠 **Smart Patterns**\nIntelligent response generation")
    with col3:
        st.info("📚 **Full Context**\nUses your actual documentation")
    
    # Initialize DevBot
    if 'devbot' not in st.session_state:
        st.session_state.devbot = LightningDevBot()
    
    # Sidebar
    with st.sidebar:
        st.header("📚 Document Manager")
        
        render_stats_dashboard()
        
        st.subheader("📁 Upload Documents")
        uploaded_files = st.file_uploader(
            "Choose files",
            type=['txt', 'md', 'py', 'js', 'yml', 'yaml', 'json', 'cfg', 'ini', 'rst'],
            accept_multiple_files=True,
            help="Upload README, setup guides, config files, code files"
        )
        
        if st.button("⚡ Process Documents", type="primary"):
            if uploaded_files:
                num_chunks = st.session_state.devbot.process_documents(uploaded_files)
                if num_chunks > 0:
                    st.success(f"✅ Processed {num_chunks} chunks in lightning speed!")
                    st.rerun()
            else:
                st.warning("Please upload files first")
        
        st.divider()
        
        st.subheader("⚡ Quick Questions")
        questions = [
            "How do I install dependencies?",
            "How do I run tests?",
            "How do I start the application?",
            "What environment variables are needed?",
            "How do I troubleshoot errors?",
        ]
        
        for question in questions:
            if st.button(f"❓ {question}", key=f"q_{hash(question)}", use_container_width=True):
                st.session_state.quick_question = question
    
    # Main chat
    st.header("💬 Lightning Fast Chat")
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    # Handle quick questions
    if hasattr(st.session_state, 'quick_question'):
        st.session_state.messages.append({
            "role": "user",
            "content": st.session_state.quick_question
        })
        del st.session_state.quick_question
        st.rerun()
    
    # Display chat
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            if message["role"] == "assistant":
                # Show metrics
                col1, col2 = st.columns([1, 3])
                with col1:
                    if message.get("response_time"):
                        st.markdown(f'<p class="response-time">⚡ {message["response_time"]}s</p>', 
                                  unsafe_allow_html=True)
                    if message.get("confidence"):
                        st.progress(message["confidence"], text=f"Confidence: {message['confidence']:.0%}")
                
                # Show sources
                if message.get("sources"):
                    with st.expander(f"📖 Sources ({len(message['sources'])})"):
                        for i, source in enumerate(message["sources"], 1):
                            st.markdown(f"""
                            <div class="source-card">
                                <strong>📄 {source['filename']}</strong> ({source['file_type']})
                                <br><small>{source['content']}</small>
                            </div>
                            """, unsafe_allow_html=True)
    
    # Chat input
    if prompt := st.chat_input("Ask about setup, installation, configuration, testing, or troubleshooting..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get instant response
        with st.chat_message("assistant"):
            # No spinner needed - response is instant!
            result = st.session_state.devbot.ask(prompt)
            st.markdown(result["answer"])
            
            # Show metrics
            col1, col2 = st.columns([1, 3])
            with col1:
                st.markdown(f'<p class="response-time">⚡ {result["response_time"]}s</p>', 
                          unsafe_allow_html=True)
                st.progress(result["confidence"], text=f"Confidence: {result['confidence']:.0%}")
            
            # Show sources
            if result["sources"]:
                with st.expander(f"📖 Sources ({len(result['sources'])})"):
                    for source in result["sources"]:
                        st.markdown(f"""
                        <div class="source-card">
                            <strong>📄 {source['filename']}</strong> ({source['file_type']})
                            <br><small>{source['content']}</small>
                        </div>
                        """, unsafe_allow_html=True)
            
            # Add to message history
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "confidence": result["confidence"],
                "response_time": result["response_time"]
            })

if __name__ == "__main__":
    main()