import { useState, useEffect, useCallback } from 'react';

// Custom lightweight SVG Icons
const UploadIcon = () => (
  <svg className="w-5 h-5 text-indigo-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12"/>
  </svg>
);

const MessageIcon = () => (
  <svg className="w-5 h-5 text-emerald-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M8 10h.01M12 10h.01M16 10h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z"/>
  </svg>
);

const FileIcon = () => (
  <svg className="w-10 h-10 text-gray-500 mb-2" fill="none" stroke="currentColor" viewBox="0 0 24 24">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"/>
  </svg>
);

export default function App() {
  const [activeTab, setActiveTab] = useState('rag'); // 'rag', 'chunks', 'vectors', 'about'
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadStatus, setUploadStatus] = useState('');
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState('');
  const [sources, setSources] = useState([]);
  const [loadingAnswer, setLoadingAnswer] = useState(false);
  const [chunks, setChunks] = useState([]);
  const [stats, setStats] = useState({ vectors: 0 });
  const [algorithm, setAlgorithm] = useState('hnsw');
  const [metric, setMetric] = useState('cosine');

  // Read a JSON body, or throw the backend's error detail
  const readJson = async (res) => {
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || data.message || `Request failed (${res.status})`);
    }
    return data;
  };

  // Fetch system statistics
  const fetchStats = useCallback(async () => {
    try {
      const res = await fetch('http://127.0.0.1:8000/stats');
      const data = await readJson(res);
      setStats(data);
    } catch (e) { console.error(e); }
  }, []);

  // Fetch document chunks with 2D spatial coordinates
  const fetchChunks = useCallback(async () => {
    try {
      const res = await fetch('http://127.0.0.1:8000/chunks');
      const data = await readJson(res);
      setChunks(data.chunks || []);
    } catch (e) { console.error(e); }
  }, []);

  useEffect(() => {
    // Initial load on mount: setState runs after the fetches resolve.
    /* eslint-disable react-hooks/set-state-in-effect */
    fetchStats();
    fetchChunks();
    /* eslint-enable react-hooks/set-state-in-effect */
  }, [fetchStats, fetchChunks]);

  // PDF File Upload Handler
  const handleFileUpload = async () => {
    if (!selectedFile) return;
    setUploadStatus('⏳ Uploading & chunking PDF into VeraDB...');
    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const res = await fetch('http://127.0.0.1:8000/upload_pdf_file', {
        method: 'POST',
        body: formData
      });
      const data = await readJson(res);
      setUploadStatus(`✅ Done! ${data.message} (${data.chunks} chunks stored)`);
      fetchStats();
      fetchChunks();
    } catch (err) {
      setUploadStatus(`❌ Upload failed: ${err.message}`);
    }
  };

  // Ask Question Handler
  const handleAsk = async () => {
    if (!question) return;
    setLoadingAnswer(true);
    setAnswer('');
    setSources([]);
    try {
      const res = await fetch('http://127.0.0.1:8000/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          algorithm,
          metric,
          top_k: 5
        })
      });
      const data = await readJson(res);
      setAnswer(data.answer || data.message);
      setSources(data.sources || []);
    } catch (e) {
      setAnswer(`❌ Error fetching answer from server: ${e.message}`);
    } finally {
      setLoadingAnswer(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#0B0F19] text-gray-100 flex flex-col font-sans">
      
      {/* 🚀 Header Navbar */}
      <header className="border-b border-gray-800 bg-[#111827] px-6 py-4 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="bg-indigo-600 px-3 py-1.5 rounded-lg text-white font-extrabold tracking-wider text-lg">V</div>
          <h1 className="text-xl font-bold tracking-wide text-white">
            VeraDB <span className="text-xs font-normal text-indigo-400 bg-indigo-950 px-2 py-0.5 rounded-full border border-indigo-800">Studio 2.0</span>
          </h1>
        </div>

        {/* Navigation Tabs */}
        <nav className="flex space-x-2 bg-gray-900 p-1 rounded-xl border border-gray-800">
          <button 
            onClick={() => setActiveTab('rag')} 
            className={`px-4 py-2 rounded-lg text-sm font-medium transition ${activeTab === 'rag' ? 'bg-indigo-600 text-white' : 'text-gray-400 hover:text-white'}`}>
            📄 Ask AI
          </button>
          <button 
            onClick={() => setActiveTab('chunks')} 
            className={`px-4 py-2 rounded-lg text-sm font-medium transition ${activeTab === 'chunks' ? 'bg-indigo-600 text-white' : 'text-gray-400 hover:text-white'}`}>
            🧩 Chunk Viewer ({chunks.length})
          </button>
          <button 
            onClick={() => setActiveTab('vectors')} 
            className={`px-4 py-2 rounded-lg text-sm font-medium transition ${activeTab === 'vectors' ? 'bg-indigo-600 text-white' : 'text-gray-400 hover:text-white'}`}>
            📊 Vector Controls
          </button>
          <button 
            onClick={() => setActiveTab('about')} 
            className={`px-4 py-2 rounded-lg text-sm font-medium transition ${activeTab === 'about' ? 'bg-indigo-600 text-white' : 'text-gray-400 hover:text-white'}`}>
            ℹ️ About Engine
          </button>
        </nav>

        {/* Live Active Node Badge */}
        <div className="flex items-center space-x-3">
          <span className="text-xs bg-emerald-950 text-emerald-400 border border-emerald-800 px-3 py-1 rounded-full flex items-center gap-1.5 font-mono">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span> Active Nodes: {stats.vectors || 0}
          </span>
        </div>
      </header>

      {/* 📱 Main Body Content */}
      <main className="flex-1 p-6 max-w-7xl w-full mx-auto">
        
        {/* PAGE 1: RAG & Ask AI */}
        {activeTab === 'rag' && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            
            {/* Left Column: PDF File Upload */}
            <div className="bg-[#111827] border border-gray-800 rounded-2xl p-6 flex flex-col space-y-4">
              <h2 className="text-lg font-semibold flex items-center gap-2 text-indigo-400">
                <UploadIcon /> 1. Upload PDF Document
              </h2>
              <div className="border-2 border-dashed border-gray-700 hover:border-indigo-500 rounded-xl p-8 flex flex-col items-center justify-center text-center transition cursor-pointer">
                <input 
                  type="file" 
                  accept=".pdf" 
                  onChange={(e) => setSelectedFile(e.target.files[0])} 
                  className="hidden" 
                  id="fileInput" 
                />
                <label htmlFor="fileInput" className="cursor-pointer flex flex-col items-center">
                  <FileIcon />
                  <span className="text-sm font-medium text-gray-300">
                    {selectedFile ? selectedFile.name : 'Select a PDF File'}
                  </span>
                  <span className="text-xs text-gray-500 mt-1">Click to browse your computer</span>
                </label>
              </div>
              <button 
                onClick={handleFileUpload} 
                className="w-full bg-indigo-600 hover:bg-indigo-500 font-semibold py-3 rounded-xl transition shadow-lg shadow-indigo-600/20 text-white">
                Upload & Index Document
              </button>
              {uploadStatus && (
                <div className="p-3 bg-gray-900 border border-gray-800 rounded-xl text-xs text-emerald-400 font-mono">
                  {uploadStatus}
                </div>
              )}
            </div>

            {/* Right Column: AI Conversation */}
            <div className="md:col-span-2 bg-[#111827] border border-gray-800 rounded-2xl p-6 flex flex-col space-y-4">
              <h2 className="text-lg font-semibold flex items-center gap-2 text-emerald-400">
                <MessageIcon /> 2. Ask Gemini LLM
              </h2>
              <div className="flex gap-2">
                <input 
                  type="text" 
                  value={question} 
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Ask any question about your document..." 
                  className="flex-1 bg-gray-900 border border-gray-800 rounded-xl px-4 py-3 text-sm focus:outline-none focus:border-indigo-500 text-white"
                />
                <button 
                  onClick={handleAsk} 
                  disabled={loadingAnswer} 
                  className="bg-emerald-600 hover:bg-emerald-500 font-semibold px-6 py-3 rounded-xl transition text-white">
                  {loadingAnswer ? 'Thinking...' : 'Ask AI'}
                </button>
              </div>

              <div className="flex-1 bg-gray-900 border border-gray-800 rounded-xl p-5 min-h-[250px] flex flex-col justify-start">
                <span className="text-xs font-mono text-gray-500 uppercase tracking-wider mb-2">Gemini Output Box</span>
                {answer ? (
                  <p className="text-emerald-300 text-sm leading-relaxed font-medium">{answer}</p>
                ) : (
                  <span className="text-gray-600 text-sm italic">AI responses derived from vector context will appear here...</span>
                )}

                {sources.length > 0 && (
                  <div className="mt-4 border-t border-gray-800 pt-3 space-y-2">
                    <span className="text-[10px] font-mono text-gray-500 uppercase tracking-wider">
                      Sources ({sources.length})
                    </span>
                    {sources.map((s, i) => (
                      <div key={`${s.id}-${i}`} className="bg-gray-950 border border-gray-800 rounded-lg p-2.5">
                        <div className="flex items-center justify-between text-[10px] font-mono text-indigo-400 mb-1">
                          <span>{s.id}</span>
                          <span className="text-emerald-400">score: {s.score}</span>
                        </div>
                        <p className="text-[11px] text-gray-400 leading-relaxed line-clamp-2">{s.text}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* PAGE 2: PDF Chunk Inspector + 2D Vector Spatial Graph */}
        {activeTab === 'chunks' && (
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-xl font-bold text-white flex items-center gap-2">
                  🧩 Extracted Text Chunks & Vector Map
                </h2>
                <span className="text-xs text-gray-400">
                  Visualizing relative vector proximity in 2D embedding space
                </span>
              </div>
              <button 
                onClick={fetchChunks} 
                className="bg-indigo-600/30 hover:bg-indigo-600 border border-indigo-500/50 text-indigo-300 hover:text-white text-xs px-3 py-1.5 rounded-lg transition">
                🔄 Refresh Graph
              </button>
            </div>

            {/* 🌟 2D Vector Spatial Topology Canvas */}
            <div className="bg-[#111827] border border-gray-800 rounded-2xl p-6 relative overflow-hidden">
              <h3 className="text-sm font-semibold text-indigo-400 mb-3 flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-indigo-400 animate-ping"></span>
                Vector Similarity Spatial Topology
              </h3>
              
              <div className="relative w-full h-64 bg-gray-950/80 rounded-xl border border-gray-800/80 p-4 flex items-center justify-center overflow-hidden">
                {/* Grid Overlay Lines */}
                <div className="absolute inset-0 bg-[radial-gradient(#1f2937_1px,transparent_1px)] [background-size:16px_16px] opacity-40"></div>

                <svg className="absolute inset-0 w-full h-full pointer-events-none">
                  {/* Connection lines between nearby chunk nodes */}
                  {chunks.map((c1, i) =>
                    chunks.slice(i + 1).map((c2, j) => {
                      const dist = Math.hypot(c1.x - c2.x, c1.y - c2.y);
                      if (dist < 40) {
                        return (
                          <line
                            key={`${i}-${j}`}
                            x1={`${c1.x}%`}
                            y1={`${c1.y}%`}
                            x2={`${c2.x}%`}
                            y2={`${c2.y}%`}
                            stroke="#6366f1"
                            strokeOpacity={1 - dist / 40}
                            strokeWidth="1.5"
                            strokeDasharray="4 2"
                          />
                        );
                      }
                      return null;
                    })
                  )}
                </svg>

                {/* Glowing Node Points */}
                {chunks.length > 0 ? (
                  chunks.map((c) => (
                    <div
                      key={c.id}
                      style={{ left: `${c.x}%`, top: `${c.y}%` }}
                      className="absolute -translate-x-1/2 -translate-y-1/2 group cursor-pointer z-10"
                    >
                      <div className="w-5 h-5 rounded-full bg-indigo-500/30 border-2 border-indigo-400 flex items-center justify-center shadow-lg shadow-indigo-500/50 group-hover:scale-125 transition-all">
                        <div className="w-2 h-2 rounded-full bg-emerald-400"></div>
                      </div>

                      {/* Tooltip on Node Hover */}
                      <div className="absolute bottom-full mb-2 left-1/2 -translate-x-1/2 hidden group-hover:flex flex-col bg-gray-900 border border-gray-700 text-xs text-gray-200 p-2.5 rounded-lg shadow-2xl w-48 z-50 pointer-events-none">
                        <span className="text-[10px] font-mono text-indigo-400 font-bold">Chunk ID: {c.id}</span>
                        <p className="line-clamp-2 text-[11px] text-gray-300 mt-1">"{c.text}"</p>
                      </div>
                    </div>
                  ))
                ) : (
                  <span className="text-gray-600 text-xs italic">
                    Upload a PDF on the 'Ask AI' page to generate vector nodes!
                  </span>
                )}
              </div>
            </div>

            {/* 📋 Chunk Text Cards Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {chunks.length > 0 ? (
                chunks.map((c, idx) => (
                  <div key={idx} className="bg-[#111827] border border-gray-800 rounded-xl p-5 flex flex-col space-y-2 hover:border-indigo-500/50 transition">
                    <div className="flex items-center justify-between border-b border-gray-800 pb-2">
                      <span className="text-xs font-mono text-indigo-400 bg-indigo-950 px-2 py-1 rounded border border-indigo-900">
                        Chunk ID: {c.id}
                      </span>
                      <span className="text-xs font-mono text-emerald-400 bg-emerald-950/50 px-2 py-0.5 rounded border border-emerald-900/50">
                        Vector Pos: ({c.x}, {c.y})
                      </span>
                    </div>
                    <p className="text-xs text-gray-300 leading-relaxed font-mono bg-gray-950 p-3 rounded-lg border border-gray-900">
                      "{c.text}"
                    </p>
                  </div>
                ))
              ) : (
                <div className="col-span-2 text-center py-12 bg-[#111827] border border-gray-800 rounded-2xl text-gray-500">
                  No chunks stored yet. Upload a PDF on the 'Ask AI' page first!
                </div>
              )}
            </div>
          </div>
        )}

        {/* PAGE 3: Vector Controls */}
        {activeTab === 'vectors' && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-[#111827] border border-gray-800 rounded-2xl p-6 space-y-4">
              <h3 className="font-semibold text-indigo-400">⚡ Engine Controls</h3>
              <div>
                <label className="text-xs text-gray-400 block mb-1">Graph Indexing Algorithm</label>
                <div className="flex gap-2">
                  {['hnsw', 'kd_tree', 'brute_force'].map((alg) => (
                    <button 
                      key={alg} 
                      onClick={() => setAlgorithm(alg)} 
                      className={`flex-1 py-2 text-xs font-mono rounded-lg border uppercase ${algorithm === alg ? 'bg-indigo-600 border-indigo-500 text-white' : 'bg-gray-900 border-gray-800 text-gray-400'}`}>
                      {alg}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="text-xs text-gray-400 block mb-1">Distance Metric Routine</label>
                <select 
                  value={metric} 
                  onChange={(e) => setMetric(e.target.value)} 
                  className="w-full bg-gray-900 border border-gray-800 rounded-xl p-3 text-xs text-gray-200">
                  <option value="cosine">Cosine Similarity</option>
                  <option value="euclidean">Euclidean Distance</option>
                  <option value="manhattan">Manhattan Metric</option>
                </select>
              </div>
            </div>

            <div className="bg-[#111827] border border-gray-800 rounded-2xl p-6 space-y-4">
              <h3 className="font-semibold text-emerald-400">📊 Live Vector Stats</h3>
              <pre className="bg-gray-950 p-4 rounded-xl border border-gray-900 text-xs font-mono text-emerald-400">
                {JSON.stringify(stats, null, 2)}
              </pre>
            </div>
          </div>
        )}

        {/* PAGE 4: About VeraDB Platform */}
        {activeTab === 'about' && (
          <div className="space-y-8">
            
            {/* 🚀 Project Mission Banner */}
            <div className="bg-[#111827] border border-gray-800 rounded-2xl p-8 shadow-xl relative overflow-hidden">
              <div className="absolute -right-10 -bottom-10 w-60 h-60 bg-indigo-600/10 rounded-full blur-3xl pointer-events-none"></div>
              
              <div className="max-w-3xl space-y-3">
                <span className="text-xs font-mono font-bold text-indigo-400 bg-indigo-950 px-3 py-1 rounded-full border border-indigo-800 tracking-wider uppercase">
                  Engine Architecture Overview
                </span>
                <h2 className="text-3xl font-extrabold text-white tracking-tight">
                  VeraDB <span className="text-indigo-400">Studio 2.0</span>
                </h2>
                <p className="text-gray-300 text-sm leading-relaxed font-normal">
                  VeraDB is an end-to-end <strong>Retrieval-Augmented Generation (RAG) platform</strong> powered by a custom-built Vector Database engine. Instead of relying on third-party vector abstractions, VeraDB indexes PDF documents into 384-dimensional vector space from scratch to orchestrate low-latency AI synthesis.
                </p>
              </div>
            </div>

            {/* 🏗️ Core Architecture Breakdown (Two-Tier Design) */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              
              {/* Tier 1: Vector DB Engine */}
              <div className="bg-[#111827] border border-gray-800 rounded-2xl p-6 space-y-4 hover:border-indigo-500/40 transition">
                <div className="flex items-center space-x-3">
                  <div className="p-2.5 bg-indigo-950 text-indigo-400 rounded-xl border border-indigo-800/60 font-mono text-sm font-bold">
                    01
                  </div>
                  <div>
                    <h3 className="font-bold text-white text-base">Custom Vector DB Core</h3>
                    <p className="text-xs text-gray-400">Low-level mathematical database layer</p>
                  </div>
                </div>
                <p className="text-xs text-gray-300 leading-relaxed">
                  Implements spatial indexing and similarity search routines over raw high-dimensional embeddings (384D vector space) using custom graph and tree structures built without external DB tools.
                </p>
                <ul className="space-y-2 text-xs font-mono text-gray-400 border-t border-gray-800/80 pt-3">
                  <li className="flex items-center gap-2">
                    <span className="text-emerald-400">✓</span> HNSW Graph Navigation &amp; KD-Tree indexing
                  </li>
                  <li className="flex items-center gap-2">
                    <span className="text-emerald-400">✓</span> Metric routines: Cosine, Euclidean, Manhattan
                  </li>
                  <li className="flex items-center gap-2">
                    <span className="text-emerald-400">✓</span> Low-level REST API endpoints (/insert, /search)
                  </li>
                </ul>
              </div>

              {/* Tier 2: Document RAG Engine */}
              <div className="bg-[#111827] border border-gray-800 rounded-2xl p-6 space-y-4 hover:border-emerald-500/40 transition">
                <div className="flex items-center space-x-3">
                  <div className="p-2.5 bg-emerald-950 text-emerald-400 rounded-xl border border-emerald-800/60 font-mono text-sm font-bold">
                    02
                  </div>
                  <div>
                    <h3 className="font-bold text-white text-base">Applied Document RAG Layer</h3>
                    <p className="text-xs text-gray-400">High-level document processing pipeline</p>
                  </div>
                </div>
                <p className="text-xs text-gray-300 leading-relaxed">
                  Converts uploaded PDFs into semantic chunks, generates sentence transformer embeddings, performs nearest-neighbor vector retrieval, and hands relevant context to Gemini LLM.
                </p>
                <ul className="space-y-2 text-xs font-mono text-gray-400 border-t border-gray-800/80 pt-3">
                  <li className="flex items-center gap-2">
                    <span className="text-indigo-400">✓</span> Automated PDF text extraction &amp; chunking
                  </li>
                  <li className="flex items-center gap-2">
                    <span className="text-indigo-400">✓</span> Gemini 2.5 Flash LLM context synthesis
                  </li>
                  <li className="flex items-center gap-2">
                    <span className="text-indigo-400">✓</span> Real-time 2D spatial vector topology rendering
                  </li>
                </ul>
              </div>

            </div>

            {/* 🔄 End-to-End Pipeline Workflow */}
            <div className="bg-[#111827] border border-gray-800 rounded-2xl p-6 space-y-4">
              <h3 className="text-sm font-bold text-gray-200 tracking-wide uppercase font-mono">
                ⚡ Execution Pipeline Flow
              </h3>
              
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4">
                <div className="bg-gray-950 p-4 rounded-xl border border-gray-800/80 space-y-1.5">
                  <span className="text-[10px] font-mono text-indigo-400 font-bold uppercase">Step 1</span>
                  <h4 className="text-xs font-bold text-white">PDF Ingestion</h4>
                  <p className="text-[11px] text-gray-400 leading-relaxed">Extracts raw text content and segments document into sequential text chunks.</p>
                </div>

                <div className="bg-gray-950 p-4 rounded-xl border border-gray-800/80 space-y-1.5">
                  <span className="text-[10px] font-mono text-indigo-400 font-bold uppercase">Step 2</span>
                  <h4 className="text-xs font-bold text-white">384D Embedding</h4>
                  <p className="text-[11px] text-gray-400 leading-relaxed">Passes chunks through SentenceTransformer to project semantic meaning into math coordinates.</p>
                </div>

                <div className="bg-gray-950 p-4 rounded-xl border border-gray-800/80 space-y-1.5">
                  <span className="text-[10px] font-mono text-emerald-400 font-bold uppercase">Step 3</span>
                  <h4 className="text-xs font-bold text-white">VeraDB Indexing</h4>
                  <p className="text-[11px] text-gray-400 leading-relaxed">Stores vectors in custom HNSW graph for sub-millisecond distance queries.</p>
                </div>

                <div className="bg-gray-950 p-4 rounded-xl border border-gray-800/80 space-y-1.5">
                  <span className="text-[10px] font-mono text-emerald-400 font-bold uppercase">Step 4</span>
                  <h4 className="text-xs font-bold text-white">Gemini Synthesis</h4>
                  <p className="text-[11px] text-gray-400 leading-relaxed">Retrieves top-k relevant chunks and feeds context into Gemini to construct accurate answers.</p>
                </div>
              </div>
            </div>

            {/* 🛠️ Tech Stack Badges */}
            <div className="bg-[#111827] border border-gray-800 rounded-2xl p-6 flex flex-wrap items-center justify-between gap-4">
              <span className="text-xs font-bold text-gray-400 uppercase font-mono tracking-wider">Engine Tech Stack:</span>
              <div className="flex flex-wrap gap-2 text-xs font-mono">
                <span className="bg-gray-900 border border-gray-800 text-indigo-300 px-3 py-1 rounded-lg">Python 3.13</span>
                <span className="bg-gray-900 border border-gray-800 text-indigo-300 px-3 py-1 rounded-lg">FastAPI</span>
                <span className="bg-gray-900 border border-gray-800 text-indigo-300 px-3 py-1 rounded-lg">PyMuPDF</span>
                <span className="bg-gray-900 border border-gray-800 text-indigo-300 px-3 py-1 rounded-lg">NumPy</span>
                <span className="bg-gray-900 border border-gray-800 text-emerald-300 px-3 py-1 rounded-lg">Gemini 2.5 Flash</span>
                <span className="bg-gray-900 border border-gray-800 text-emerald-300 px-3 py-1 rounded-lg">React 19 + Vite</span>
                <span className="bg-gray-900 border border-gray-800 text-emerald-300 px-3 py-1 rounded-lg">Tailwind CSS v4</span>
              </div>
            </div>

          </div>
        )}

      </main>
    </div>
  );
}