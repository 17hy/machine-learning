"""
项目7：RAG系统搭建
检索增强生成系统
"""
from langchain.document_loaders import DirectoryLoader
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Pinecone
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
import pinecone


def setup_rag_system(docs_path, pinecone_api_key, pinecone_env):
    """搭建RAG系统"""
    
    # 加载文档
    loader = DirectoryLoader(docs_path)
    documents = loader.load()
    
    # 初始化Embedding模型
    embeddings = OpenAIEmbeddings()
    
    # 初始化Pinecone
    pinecone.init(api_key=pinecone_api_key, environment=pinecone_env)
    
    # 创建向量数据库
    vectorstore = Pinecone.from_documents(documents, embeddings, index_name="documents")
    
    # 初始化LLM
    llm = ChatOpenAI(temperature=0, model_name="gpt-3.5-turbo")
    
    # 创建RAG链
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever()
    )
    
    return qa


def query(qa_system, question):
    """查询RAG系统"""
    result = qa_system.run(question)
    return result
