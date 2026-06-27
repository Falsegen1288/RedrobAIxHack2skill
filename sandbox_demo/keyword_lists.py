"""
keyword_lists.py
Master keyword lists for Stage 3 qualification signals.
All lists are lowercase. Use .lower() before matching.
"""

# ── TECHNICAL SKILLS ─────────────────────────────────────────────────────────

# Embedding / Dense Retrieval keywords
EMBEDDING_KEYWORDS = [
    'sentence-transformer', 'sentence transformer', 'sbert',
    'bge', 'bge-m3', 'bge-large', 'bge-small',
    'e5', 'e5-large', 'multilingual-e5',
    'openai embedding', 'ada embedding', 'text-embedding',
    'cohere embed', 'cohere rerank',
    'dense retrieval', 'dense passage retrieval', 'dpr',
    'bi-encoder', 'bi encoder', 'dual encoder',
    'semantic embedding', 'contrastive learning',
    'msmarco', 'beir', 'mteb',
    'embedding model', 'embedding pipeline',
    'huggingface embedding', 'transformers embedding',
    'universal sentence encoder', 'use',
    'instructor embedding', 'instructor-xl',
    'jina', 'nomic', 'voyage',
]

# Vector Database / Hybrid Search keywords
VECTOR_DB_KEYWORDS = [
    'pinecone', 'weaviate', 'qdrant', 'milvus', 'chroma', 'chromadb',
    'faiss', 'faiss index', 'indexflatip', 'indexhnsw',
    'pgvector', 'pg vector', 'postgres vector',
    'opensearch', 'open search', 'elasticsearch vector',
    'redis vector', 'redis search', 'redisearch',
    'lancedb', 'vespa', 'zilliz',
    'vector store', 'vector database', 'vector db',
    'vector index', 'ann index', 'approximate nearest neighbor',
    'hnsw', 'ivf', 'product quantization', 'pq index',
    'hybrid search', 'sparse dense fusion', 'bm25 rerank',
    'keyword vector hybrid', 'reciprocal rank fusion', 'rrf',
    'semantic search pipeline', 'retrieval pipeline',
]

# Ranking Evaluation Framework keywords
RANKING_EVAL_KEYWORDS = [
    'ndcg', 'normalized discounted cumulative gain',
    'mrr', 'mean reciprocal rank',
    'map', 'mean average precision',
    'precision@', 'recall@', 'p@10', 'p@5', 'r@10',
    'a/b test', 'ab test', 'online evaluation',
    'offline evaluation', 'offline eval',
    'relevance judgment', 'relevance label', 'qrel',
    'learning to rank', 'ltr', 'learning-to-rank',
    'lambdamart', 'lambdarank', 'ranknet',
    'pairwise ranking', 'listwise ranking', 'pointwise ranking',
    'ranking metric', 'retrieval metric',
    'click-through rate', 'ctr ranking',
    'interleaving test', 'counterfactual eval',
    'trec', 'beir benchmark',
]

# Fine-tuning keywords (nice-to-have)
FINETUNING_KEYWORDS = [
    'lora', 'qlora', 'peft', 'rlhf', 'rlaif',
    'fine-tun', 'finetuning', 'fine tuning',
    'instruction tuning', 'supervised fine-tuning', 'sft',
    'dpo', 'direct preference optimization',
    'reward model', 'reward modeling',
    'adapter', 'prefix tuning', 'prompt tuning',
    'full finetuning', 'continued pretraining',
]

# LLM / Generative AI (necessary but not sufficient)
LLM_KEYWORDS = [
    'llm', 'large language model', 'gpt', 'gpt-4', 'gpt-3',
    'claude', 'gemini', 'mistral', 'llama', 'llama2', 'llama3',
    'falcon', 'phi', 'qwen', 'mixtral',
    'transformer', 'attention mechanism', 'self-attention',
    'generative ai', 'foundation model',
    'openai api', 'anthropic api',
    'langchain', 'llamaindex', 'llama_index',
    'rag', 'retrieval augmented generation',
    'chain of thought', 'prompt engineering',
]

# RAG / Retrieval-augmented keywords
RAG_KEYWORDS = [
    'rag', 'retrieval augmented generation',
    'retrieval augmented', 'document retrieval',
    'knowledge base retrieval', 'context retrieval',
    'chunk', 'chunking strategy', 'text splitting',
    'reranking', 'reranker', 'cross-encoder rerank',
    'hyde', 'hypothetical document embedding',
    'multi-hop retrieval', 'iterative retrieval',
    'parent document retrieval', 'small-to-big retrieval',
]

# MLOps / Production ML keywords
MLOPS_KEYWORDS = [
    'mlflow', 'mlops', 'weights & biases', 'wandb',
    'model serving', 'model deployment', 'inference serving',
    'triton', 'torchserve', 'bentoml', 'ray serve',
    'kubeflow', 'sagemaker', 'vertex ai', 'azure ml',
    'feature store', 'feast', 'tecton',
    'model monitoring', 'drift detection', 'data drift',
    'a/b deployment', 'canary deployment', 'shadow mode',
    'docker', 'kubernetes', 'k8s', 'helm',
    'distributed training', 'data parallel', 'model parallel',
    'deepspeed', 'fsdp', 'accelerate',
]

# Python / Software Engineering keywords
PYTHON_ENGINEERING_KEYWORDS = [
    'python', 'pyspark', 'asyncio', 'fastapi', 'flask',
    'pytest', 'unit test', 'integration test',
    'numpy', 'pandas', 'scikit-learn', 'sklearn',
    'pytorch', 'tensorflow', 'jax',
    'type hint', 'mypy', 'pydantic',
    'poetry', 'pip', 'conda',
    'git', 'github', 'gitlab', 'ci/cd',
    'code review', 'pull request', 'pr review',
    'clean code', 'refactor', 'modular',
    'microservice', 'rest api', 'grpc',
]

# ── COMPANY CLASSIFICATION ────────────────────────────────────────────────────

# Pure IT Services / Consulting firms (DISQUALIFIER if career-long)
IT_SERVICE_FIRMS = [
    'tcs', 'tata consultancy', 'infosys', 'wipro', 'hcl technologies',
    'hcl tech', 'tech mahindra', 'mindtree', 'mphasis', 'accenture',
    'capgemini', 'cognizant', 'ibm global', 'ibm india',
    'l&t infotech', 'ltimindtree', 'lti mindtree',
    'hexaware', 'niit technologies', 'zensar', 'mastech',
    'kpit', 'cyient', 'birlasoft', 'sonata software',
    'persistent systems', 'firstsource', 'wns global',
    'genpact', 'ey', 'deloitte', 'pwc', 'kpmg', 'bain',
    'mckinsey', 'bcg', 'roland berger',
]

# Known good product companies in AI/ML space (positive signal)
PRODUCT_AI_COMPANIES = [
    'google', 'meta', 'microsoft', 'amazon', 'apple', 'netflix',
    'openai', 'anthropic', 'deepmind', 'hugging face', 'huggingface',
    'cohere', 'mistral', 'stability ai', 'databricks', 'snowflake',
    'stripe', 'razorpay', 'paytm', 'phonepe', 'cred', 'groww',
    'flipkart', 'meesho', 'swiggy', 'zomato', 'ola', 'uber',
    'byju', 'unacademy', 'vedantu', 'toppr',
    'freshworks', 'zoho', 'chargebee', 'postman', 'browserstack',
    'hasura', 'setu', 'sarvam', 'krutrim', 'nference',
    'sigmoid', 'fractal analytics', 'mu sigma',
    'sharechat', 'dailyhunt', 'inmobi', 'moengage',
    'lenskart', 'healthifyme', 'practo',
    'redrob', 'springworks', 'darwinbox',
]

# Research / Academic institutions (soft disqualifier if ONLY these)
RESEARCH_INSTITUTIONS = [
    'iit', 'iim', 'iiit', 'iiser', 'nit',
    'university', 'college', 'institute',
    'research lab', 'research center', 'research centre',
    'mit', 'stanford', 'cmu', 'oxford', 'cambridge',
    'phd', 'postdoc', 'post-doc', 'research associate',
    'research scientist', 'research engineer',
    'tifr', 'iisc', 'cds', 'cmie',
    'microsoft research', 'google research', 'meta research',
    'ibm research', 'adobe research', 'samsung research',
]

# ── ROLE TITLE CLASSIFICATION ─────────────────────────────────────────────────

# Coding/engineering titles (positive — actively writing code)
ENGINEERING_TITLES = [
    'software engineer', 'ml engineer', 'ai engineer', 'data scientist',
    'research engineer', 'applied scientist', 'applied ml',
    'nlp engineer', 'search engineer', 'ranking engineer',
    'data engineer', 'backend engineer', 'full stack',
    'platform engineer', 'infra engineer', 'infrastructure',
    'senior engineer', 'staff engineer', 'principal engineer',
    'sde', 'sde-2', 'sde-3', 'member of technical staff', 'mts',
    'analytics engineer',
]

# Non-coding / management titles (soft disqualifier)
NON_CODING_TITLES = [
    'manager', 'director', 'vp', 'vice president', 'head of',
    'chief', 'cto', 'cpo', 'ceo', 'president',
    'product manager', 'program manager', 'project manager',
    'tech lead', 'technical lead', 'engineering manager',
    'solutions architect', 'enterprise architect',
    'consultant', 'strategy', 'business analyst',
    'operations manager', 'delivery manager',
]

# CV/Speech/Robotics domain keywords (disqualifier if primary, no NLP)
CV_SPEECH_KEYWORDS = [
    'computer vision', 'image classification', 'object detection',
    'image segmentation', 'face recognition', 'ocr',
    'speech recognition', 'speech synthesis', 'asr', 'tts',
    'audio processing', 'waveform', 'spectrogram',
    'robotics', 'ros', 'autonomous driving', 'lidar',
    'point cloud', 'slam', 'robot operating system',
    'video understanding', 'action recognition',
]

# NLP / IR domain keywords (positive — needed for the role)
NLP_IR_KEYWORDS = [
    'nlp', 'natural language processing', 'text', 'language model',
    'information retrieval', 'search', 'ranking', 'retrieval',
    'question answering', 'reading comprehension',
    'text classification', 'sentiment', 'named entity',
    'ner', 'relation extraction', 'summarization', 'translation',
    'dialogue', 'chatbot', 'conversational ai',
    'entity linking', 'knowledge graph', 'knowledge base',
    'passage retrieval', 'document ranking', 'web search',
    'semantic similarity', 'text matching', 'duplicate detection',
]

# LangChain wrapper red flag keywords (pure wrapper without foundations)
WRAPPER_ONLY_KEYWORDS = [
    'langchain agent', 'openai api wrapper', 'chatbot using langchain',
    'chatgpt wrapper', 'gpt wrapper', 'llm wrapper',
    'prompt template', 'prompt chain',
]

# Location keywords for India-based acceptable cities
ACCEPTABLE_INDIA_CITIES = [
    'pune', 'noida', 'delhi', 'ncr', 'gurgaon', 'gurugram',
    'hyderabad', 'mumbai', 'bombay', 'bangalore', 'bengaluru',
    'chennai', 'india',
]
