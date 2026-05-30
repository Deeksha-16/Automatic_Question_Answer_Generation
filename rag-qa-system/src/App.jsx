import { useState, useCallback, useRef } from 'react';
import * as pdfjsLib from 'pdfjs-dist';
import pdfjsWorker from 'pdfjs-dist/build/pdf.worker.min.mjs?url';

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfjsWorker;

// ─── Resume links — update these with your actual URLs ───────────────────────
const RESUME_LINKS = {
  github:   'https://github.com/ritikachandel430',       // ← update
  linkedin: 'https://linkedin.com/in/ritika-singh',      // ← update
  leetcode: 'https://leetcode.com/ritikachandel430',     // ← update
};

// ─── Sample document ──────────────────────────────────────────────────────────
const SAMPLE_DOC = `Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing computer programs that can access data and use it to learn for themselves.

The process begins with observations or data, such as examples, direct experience, or instruction, so that computers can look for patterns in data and make better decisions in the future. The primary aim is to allow computers to learn automatically without human intervention and adjust actions accordingly.

There are three main types of machine learning: supervised learning, unsupervised learning, and reinforcement learning. In supervised learning, the algorithm is trained on labeled data, where the correct answers are provided. The model learns to map inputs to outputs based on example input-output pairs.

Unsupervised learning involves training on unlabeled data. The algorithm tries to find patterns and relationships within the data without any guidance. Clustering and dimensionality reduction are common unsupervised learning tasks.

Reinforcement learning is a type of machine learning where an agent learns to make decisions by interacting with an environment. The agent receives rewards or penalties based on its actions and learns to maximize cumulative rewards over time.

Neural networks are computing systems inspired by biological neural networks in animal brains. They consist of layers of interconnected nodes or neurons that process information using connectionist approaches to computation. Deep learning uses neural networks with many layers to learn hierarchical representations of data.

Natural language processing (NLP) is a branch of AI that deals with the interaction between computers and humans using natural language. It enables computers to understand, interpret, and generate human language in a valuable way. Applications include machine translation, sentiment analysis, and question answering systems.`;

// ─── PDF extraction ────────────────────────────────────────────────────────────
async function extractTextFromPDF(file) {
  const arrayBuffer = await file.arrayBuffer();
  const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
  let fullText = '';
  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    const pageText = content.items
      .map(item => item.str)
      .join(' ')
      .replace(/\s+/g, ' ');
    fullText += pageText + '\n\n';
  }
  return { text: fullText.trim(), numPages: pdf.numPages };
}

// ─── RAG helpers ───────────────────────────────────────────────────────────────
function chunkText(text, size = 450) {
  const sentences = text.split(/(?<=[.!?])\s+/).filter(s => s.trim().length > 15);
  const chunks = [];
  let current = '';
  for (const s of sentences) {
    if (current.length + s.length > size && current.length > 0) {
      chunks.push(current.trim());
      current = s;
    } else {
      current += (current ? ' ' : '') + s.trim();
    }
  }
  if (current.trim()) chunks.push(current.trim());
  return chunks;
}

function retrieveChunks(chunks, query, topK = 3) {
  if (!query.trim()) return chunks.slice(0, topK).map((c, i) => ({ chunk: c, index: i, score: 1 }));
  const kws = query.toLowerCase().split(/\s+/).filter(k => k.length > 2);
  return chunks
    .map((chunk, index) => {
      const lower = chunk.toLowerCase();
      const score = kws.reduce((acc, kw) => acc + (lower.split(kw).length - 1), 0);
      return { chunk, index, score };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}

// ─── Prompts ───────────────────────────────────────────────────────────────────
function buildGeneratePrompt(type, context, topic, numQ) {
  const focus = topic ? `\nFocus specifically on: ${topic}` : '';
  const n = numQ;
  if (type === 'mcq')
    return `Generate ${n} multiple choice questions from this text. Each must have 4 options (A/B/C/D) and a clear correct answer.${focus}\n\nText:\n${context}\n\nReturn ONLY a JSON array, no markdown:\n[{"question":"...","options":["A. ...","B. ...","C. ...","D. ..."],"answer":"A","explanation":"..."}]`;
  if (type === 'fill')
    return `Generate ${n} fill-in-the-blank questions from this text. Use ___ for the blank.${focus}\n\nText:\n${context}\n\nReturn ONLY a JSON array, no markdown:\n[{"question":"The ___ enables...","answer":"...","hint":"..."}]`;
  return `Generate ${n} short answer questions from this text. Questions should require 2-3 sentence answers.${focus}\n\nText:\n${context}\n\nReturn ONLY a JSON array, no markdown:\n[{"question":"...","answer":"...","keywords":["...","..."]}]`;
}

function buildEvalPrompt(questions, answers, type) {
  const pairs = questions.map((q, i) => ({
    q: q.question,
    correct: q.answer,
    user: answers[i] || '(no answer)',
    ...(type === 'mcq' ? { options: q.options } : type === 'fill' ? { hint: q.hint } : { keywords: q.keywords }),
  }));
  return `Evaluate these student answers. Be constructive, accurate, and educational.\n\n${JSON.stringify(pairs, null, 2)}\n\nReturn ONLY JSON, no markdown:\n{"scores":[{"index":0,"score":8,"feedback":"...","correct":true}],"totalScore":75,"grade":"B+","summary":"..."}`;
}

// ─── API call ──────────────────────────────────────────────────────────────────
async function callClaude(messages, maxTokens = 2000) {
  const res = await fetch('/api/messages', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: 'claude-sonnet-4-20250514',
      max_tokens: maxTokens,
      messages,
    }),
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.error || 'API error');
  }
  const data = await res.json();
  const raw = data.content.map(c => c.text || '').join('').replace(/```json|```/g, '').trim();
  return JSON.parse(raw);
}

// ─── Constants ─────────────────────────────────────────────────────────────────
const Q_TYPES = [
  { id: 'mcq',   label: 'MCQ',            icon: '⊙' },
  { id: 'fill',  label: 'Fill-in-blank',  icon: '⊘' },
  { id: 'short', label: 'Short answer',   icon: '⊞' },
];

const scoreColor = s => s >= 8 ? '#059669' : s >= 5 ? '#D97706' : '#DC2626';
const gradeColor = g => {
  if (!g) return '#6B7280';
  return { A: '#059669', B: '#0284C7', C: '#D97706', D: '#DC2626', F: '#991B1B' }[g[0]] || '#6B7280';
};

// ─── Main component ────────────────────────────────────────────────────────────
export default function RAGQASystem() {
  const [docText, setDocText]       = useState(SAMPLE_DOC);
  const [topic, setTopic]           = useState('');
  const [qType, setQType]           = useState('mcq');
  const [numQ, setNumQ]             = useState(4);
  const [chunks, setChunks]         = useState([]);
  const [retrieved, setRetrieved]   = useState([]);
  const [questions, setQuestions]   = useState([]);
  const [answers, setAnswers]       = useState({});
  const [evaluation, setEvaluation] = useState(null);
  const [step, setStep]             = useState(0);
  const [showChunks, setShowChunks] = useState(false);

  // PDF state
  const [pdfFile, setPdfFile]       = useState(null);
  const [pdfLoading, setPdfLoading] = useState(false);
  const [pdfInfo, setPdfInfo]       = useState(null); // { name, numPages }
  const [dragOver, setDragOver]     = useState(false);

  // Loading states
  const [genLoading, setGenLoading] = useState(false);
  const [evalLoading, setEvalLoading] = useState(false);
  const [error, setError]           = useState('');

  const fileInputRef = useRef(null);
  const questionsRef = useRef(null);
  const evalRef      = useRef(null);

  // ── PDF handlers ──────────────────────────────────────────────────────────────
  const processPDF = useCallback(async (file) => {
    if (!file || file.type !== 'application/pdf') {
      setError('Please upload a valid PDF file.');
      return;
    }
    setPdfLoading(true);
    setError('');
    try {
      const { text, numPages } = await extractTextFromPDF(file);
      if (!text.trim()) throw new Error('Could not extract text. The PDF may be scanned/image-based.');
      setDocText(text);
      setPdfInfo({ name: file.name, numPages });
      setPdfFile(file);
      setChunks([]);
      setQuestions([]);
      setAnswers({});
      setEvaluation(null);
      setStep(0);
    } catch (e) {
      setError(`PDF error: ${e.message}`);
    }
    setPdfLoading(false);
  }, []);

  const handleFileDrop = useCallback(e => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) processPDF(file);
  }, [processPDF]);

  const handleFileInput = useCallback(e => {
    const file = e.target.files[0];
    if (file) processPDF(file);
    e.target.value = '';
  }, [processPDF]);

  // ── Generate ──────────────────────────────────────────────────────────────────
  const handleGenerate = useCallback(async () => {
    if (!docText.trim()) return;
    setGenLoading(true);
    setError('');
    setEvaluation(null);
    setAnswers({});

    const allChunks = chunkText(docText);
    setChunks(allChunks);
    const ret = retrieveChunks(allChunks, topic);
    setRetrieved(ret);
    const context = ret.map(r => r.chunk).join('\n\n');

    try {
      const parsed = await callClaude(
        [{ role: 'user', content: buildGeneratePrompt(qType, context, topic, numQ) }],
        2000
      );
      setQuestions(Array.isArray(parsed) ? parsed.slice(0, numQ) : []);
      setStep(2);
      setTimeout(() => questionsRef.current?.scrollIntoView({ behavior: 'smooth' }), 100);
    } catch (e) {
      setError(`Generation failed: ${e.message}`);
    }
    setGenLoading(false);
  }, [docText, topic, qType, numQ]);

  // ── Evaluate ──────────────────────────────────────────────────────────────────
  const handleEvaluate = useCallback(async () => {
    if (!Object.keys(answers).length) return;
    setEvalLoading(true);
    setError('');
    try {
      const result = await callClaude(
        [{ role: 'user', content: buildEvalPrompt(questions, answers, qType) }],
        1500
      );
      setEvaluation(result);
      setStep(3);
      setTimeout(() => evalRef.current?.scrollIntoView({ behavior: 'smooth' }), 100);
    } catch (e) {
      setError(`Evaluation failed: ${e.message}`);
    }
    setEvalLoading(false);
  }, [questions, answers, qType]);

  const answeredCount = Object.keys(answers).length;

  // ─── Render ───────────────────────────────────────────────────────────────────
  return (
    <div style={{ fontFamily: "'DM Mono','Fira Code',monospace", background: '#0C0C0F', minHeight: '100vh', color: '#E8E6E0' }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@400;600;700;800&display=swap');
        textarea,input,select { outline: none !important; font-family: 'DM Mono','Fira Code',monospace; }
        textarea::placeholder,input::placeholder { color: #3D3D4A; }
        .btn-primary { background:#E8E6E0;color:#0C0C0F;border:none;padding:10px 24px;font-family:'Syne',sans-serif;font-weight:700;font-size:13px;letter-spacing:.08em;text-transform:uppercase;cursor:pointer;transition:all .15s;border-radius:2px; }
        .btn-primary:hover { background:#F5F5EE;transform:translateY(-1px); }
        .btn-primary:disabled { background:#2A2A32;color:#4A4A55;cursor:not-allowed;transform:none; }
        .btn-ghost { background:transparent;color:#9999A8;border:1px solid #2A2A32;padding:8px 16px;font-family:'DM Mono',monospace;font-size:12px;cursor:pointer;transition:all .15s;border-radius:2px; }
        .btn-ghost:hover { border-color:#4A4A55;color:#E8E6E0; }
        .btn-ghost.active { border-color:#7C6AF0;color:#A89EF8;background:rgba(124,106,240,.08); }
        .field { width:100%;background:#161620;border:1px solid #2A2A32;color:#E8E6E0;padding:10px 14px;font-size:13px;border-radius:2px;transition:border-color .2s; }
        .field:focus { border-color:#7C6AF0; }
        .option-btn { display:block;width:100%;text-align:left;background:#161620;border:1px solid #2A2A32;color:#9999A8;padding:10px 14px;font-size:12px;cursor:pointer;transition:all .15s;border-radius:2px;margin-bottom:6px;font-family:'DM Mono',monospace; }
        .option-btn:hover { border-color:#4A4A55;color:#E8E6E0; }
        .option-btn.selected { border-color:#7C6AF0;color:#A89EF8;background:rgba(124,106,240,.1); }
        .option-btn.correct { border-color:#059669;color:#34D399;background:rgba(5,150,105,.08); }
        .option-btn.wrong   { border-color:#DC2626;color:#F87171;background:rgba(220,38,38,.08); }
        .tag { display:inline-block;background:#1A1A26;border:1px solid #2A2A38;color:#7C6AF0;font-size:10px;padding:2px 7px;border-radius:1px;letter-spacing:.05em; }
        .pulse { animation:pulse 1.5s ease-in-out infinite; }
        @keyframes pulse { 0%,100%{opacity:1}50%{opacity:.4} }
        .fade-in { animation:fadeIn .4s ease; }
        @keyframes fadeIn { from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)} }
        .drop-zone { border:1px dashed #2A2A32;border-radius:2px;padding:24px;text-align:center;cursor:pointer;transition:all .2s;background:#0F0F18; }
        .drop-zone:hover,.drop-zone.drag { border-color:#7C6AF0;background:rgba(124,106,240,.04); }
        .chunk-pill { background:#161620;border:1px solid #2A2A32;border-radius:2px;padding:8px 10px;font-size:11px;line-height:1.5;transition:border-color .2s; }
        .chunk-pill.active { border-color:#7C6AF0;background:rgba(124,106,240,.06); }
        a { color:#7C6AF0;text-decoration:none; }
        a:hover { color:#A89EF8;text-decoration:underline; }
        .step-pill { font-size:10px;padding:4px 10px;border-radius:1px;letter-spacing:.06em;transition:all .2s; }
      `}</style>

      {/* ── Header ── */}
      <div style={{ borderBottom:'1px solid #1E1E28',padding:'16px 28px',display:'flex',alignItems:'center',justifyContent:'space-between',position:'sticky',top:0,background:'#0C0C0F',zIndex:10 }}>
        <div style={{ display:'flex',alignItems:'center',gap:12 }}>
          <div style={{ width:28,height:28,background:'#7C6AF0',borderRadius:2,display:'flex',alignItems:'center',justifyContent:'center',fontSize:14 }}>⟡</div>
          <div>
            <div style={{ fontFamily:"'Syne',sans-serif",fontWeight:800,fontSize:15,letterSpacing:'.06em' }}>RAG·QA</div>
            <div style={{ fontSize:10,color:'#4A4A58',letterSpacing:'.08em' }}>RETRIEVAL-AUGMENTED GENERATION</div>
          </div>
        </div>
        <div style={{ display:'flex',gap:6 }}>
          {['01 INPUT','02 CHUNKS','03 QUESTIONS','04 EVAL'].map((s,i) => (
            <div key={i} className="step-pill" style={{ border:`1px solid ${step===i?'#7C6AF0':'#1E1E28'}`,color:step===i?'#A89EF8':step>i?'#4A5568':'#2E2E3A',background:step===i?'rgba(124,106,240,.08)':'transparent' }}>{s}</div>
          ))}
        </div>
      </div>

      <div style={{ maxWidth:920,margin:'0 auto',padding:'32px 28px' }}>

        {/* ── Error banner ── */}
        {error && (
          <div style={{ background:'rgba(220,38,38,.08)',border:'1px solid #4A1A1A',borderRadius:2,padding:'10px 14px',marginBottom:20,fontSize:13,color:'#F87171',display:'flex',justifyContent:'space-between' }}>
            <span>⚠ {error}</span>
            <button onClick={() => setError('')} style={{ background:'none',border:'none',color:'#F87171',cursor:'pointer',fontSize:16,lineHeight:1 }}>×</button>
          </div>
        )}

        {/* ── 01 Document ── */}
        <div style={{ marginBottom:28 }}>
          <SectionHeader label="01 — DOCUMENT" badge={chunks.length > 0 ? `${chunks.length} chunks` : 'not chunked'} />

          {/* PDF drop zone */}
          <div
            className={`drop-zone${dragOver ? ' drag' : ''}`}
            style={{ marginBottom:12 }}
            onDragOver={e => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleFileDrop}
            onClick={() => fileInputRef.current?.click()}
          >
            <input ref={fileInputRef} type="file" accept=".pdf" style={{ display:'none' }} onChange={handleFileInput} />
            {pdfLoading ? (
              <div style={{ fontSize:13,color:'#7C6AF0' }} className="pulse">⟳ Extracting text from PDF...</div>
            ) : pdfInfo ? (
              <div>
                <div style={{ fontSize:13,color:'#34D399',marginBottom:4 }}>✓ {pdfInfo.name}</div>
                <div style={{ fontSize:11,color:'#4A4A58' }}>{pdfInfo.numPages} pages · {docText.split(/\s+/).filter(Boolean).length} words extracted</div>
                <div style={{ fontSize:11,color:'#3D3D4A',marginTop:6 }}>Click or drop to replace</div>
              </div>
            ) : (
              <div>
                <div style={{ fontSize:22,marginBottom:6,color:'#3D3D4A' }}>⊕</div>
                <div style={{ fontSize:13,color:'#6060708' }}>Drop a PDF here or <span style={{ color:'#7C6AF0' }}>click to upload</span></div>
                <div style={{ fontSize:11,color:'#3D3D4A',marginTop:4 }}>Supports text-based PDFs (research papers, textbooks, notes)</div>
              </div>
            )}
          </div>

          {/* Text area */}
          <textarea
            value={docText}
            onChange={e => { setDocText(e.target.value); setChunks([]); setQuestions([]); setStep(0); setPdfInfo(null); }}
            rows={7}
            className="field"
            style={{ fontSize:12,lineHeight:1.8,color:'#C8C6C0',resize:'vertical' }}
            placeholder="Or paste your study material, research paper, or any text here..."
          />
          <div style={{ display:'flex',justifyContent:'space-between',alignItems:'center',marginTop:6 }}>
            <span style={{ fontSize:11,color:'#3D3D4A' }}>{docText.split(/\s+/).filter(Boolean).length} words</span>
            <button className="btn-ghost" style={{ fontSize:11,padding:'4px 10px' }} onClick={() => { setDocText(SAMPLE_DOC); setChunks([]); setQuestions([]); setStep(0); setPdfInfo(null); }}>load sample</button>
          </div>
        </div>

        {/* ── Config row ── */}
        <div style={{ display:'grid',gridTemplateColumns:'1fr 1fr 130px',gap:16,marginBottom:24 }}>
          <div>
            <FieldLabel>TOPIC / FOCUS (optional)</FieldLabel>
            <input value={topic} onChange={e => setTopic(e.target.value)} className="field" style={{ padding:'9px 12px' }} placeholder="e.g. neural networks, NLP..." />
          </div>
          <div>
            <FieldLabel>QUESTION TYPE</FieldLabel>
            <div style={{ display:'flex',gap:6 }}>
              {Q_TYPES.map(t => (
                <button key={t.id} className={`btn-ghost${qType===t.id?' active':''}`} style={{ flex:1,textAlign:'center',padding:'9px 4px',fontSize:11 }} onClick={() => setQType(t.id)}>
                  <div>{t.icon}</div><div style={{ marginTop:2 }}>{t.label}</div>
                </button>
              ))}
            </div>
          </div>
          <div>
            <FieldLabel>COUNT</FieldLabel>
            <select value={numQ} onChange={e => setNumQ(+e.target.value)} className="field" style={{ padding:'9px 12px',cursor:'pointer' }}>
              {[3,4,5].map(n => <option key={n} value={n}>{n} questions</option>)}
            </select>
          </div>
        </div>

        <button className="btn-primary" style={{ width:'100%',padding:14,fontSize:14 }} onClick={handleGenerate} disabled={genLoading || !docText.trim()}>
          {genLoading ? <span className="pulse">⟳ Chunking → Retrieving → Generating…</span> : '⟡ Generate Questions'}
        </button>

        {/* ── 02 RAG Pipeline viz ── */}
        {chunks.length > 0 && (
          <div style={{ marginTop:32 }} className="fade-in">
            <SectionHeader label="02 — RAG PIPELINE" extra={
              <button className="btn-ghost" style={{ fontSize:11,padding:'4px 10px' }} onClick={() => setShowChunks(!showChunks)}>
                {showChunks ? 'hide chunks' : 'show chunks'}
              </button>
            } />

            {/* Pipeline flow */}
            <div style={{ display:'flex',alignItems:'center',background:'#0F0F18',border:'1px solid #1E1E28',borderRadius:2,padding:'14px 20px',marginBottom:14,overflowX:'auto',gap:0 }}>
              {[
                { label:'Document',   sub:`${docText.split(/\s+/).filter(Boolean).length} words`, col:'#4A4A58' },
                '→',
                { label:'Chunker',    sub:`${chunks.length} chunks`, col:'#7C6AF0' },
                '→',
                { label:'Retriever',  sub:topic?`"${topic.slice(0,12)}"`:'top-3 chunks', col:'#059669' },
                '→',
                { label:'Context',    sub:`${retrieved.length} chunks used`, col:'#D97706' },
                '→',
                { label:'Claude API', sub:`${questions.length}/${numQ} Q generated`, col:'#E879F9' },
              ].map((n, i) => n === '→' ? (
                <div key={i} style={{ color:'#2E2E3A',fontSize:18,padding:'0 10px',flexShrink:0 }}>→</div>
              ) : (
                <div key={i} style={{ textAlign:'center',flexShrink:0 }}>
                  <div style={{ fontSize:11,fontFamily:"'Syne',sans-serif",fontWeight:700,color:n.col,letterSpacing:'.04em' }}>{n.label}</div>
                  <div style={{ fontSize:10,color:'#4A4A58',marginTop:2 }}>{n.sub}</div>
                </div>
              ))}
            </div>

            {showChunks && (
              <div style={{ display:'grid',gridTemplateColumns:'repeat(auto-fill,minmax(260px,1fr))',gap:8,marginBottom:12 }}>
                {chunks.map((c, i) => {
                  const isRet = retrieved.some(r => r.index === i);
                  return (
                    <div key={i} className={`chunk-pill${isRet?' active':''}`}>
                      <div style={{ display:'flex',justifyContent:'space-between',marginBottom:4 }}>
                        <span style={{ fontSize:10,color:isRet?'#7C6AF0':'#3D3D4A',letterSpacing:'.06em' }}>CHUNK {String(i+1).padStart(2,'0')}</span>
                        {isRet && <span style={{ fontSize:10,color:'#7C6AF0' }}>✓ retrieved</span>}
                      </div>
                      <div style={{ fontSize:11,color:isRet?'#C0BEBA':'#555560',lineHeight:1.6,overflow:'hidden',display:'-webkit-box',WebkitLineClamp:3,WebkitBoxOrient:'vertical' }}>{c}</div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* ── 03 Questions ── */}
        {questions.length > 0 && (
          <div style={{ marginTop:32 }} className="fade-in" ref={questionsRef}>
            <SectionHeader label="03 — QUESTIONS" badge={qType.toUpperCase()} />

            {questions.map((q, qi) => {
              const evalResult = evaluation?.scores?.find(s => s.index === qi);
              return (
                <div key={qi} style={{ background:'#0F0F18',border:`1px solid ${evalResult?(evalResult.correct?'#1A4A38':'#4A1A1A'):'#1E1E28'}`,borderRadius:2,padding:20,marginBottom:14,transition:'border-color .3s' }}>
                  <div style={{ display:'flex',gap:14,alignItems:'flex-start',marginBottom:14 }}>
                    <div style={{ minWidth:28,height:28,background:'#1A1A26',border:'1px solid #2A2A38',display:'flex',alignItems:'center',justifyContent:'center',fontFamily:"'Syne',sans-serif",fontWeight:800,fontSize:11,color:'#7C6AF0',flexShrink:0 }}>Q{qi+1}</div>
                    <div style={{ fontSize:14,color:'#E8E6E0',lineHeight:1.7,flex:1 }}>{q.question}</div>
                    {evalResult && (
                      <div style={{ minWidth:36,textAlign:'center',flexShrink:0 }}>
                        <div style={{ fontSize:20,fontFamily:"'Syne',sans-serif",fontWeight:800,color:scoreColor(evalResult.score),lineHeight:1 }}>{evalResult.score}</div>
                        <div style={{ fontSize:9,color:'#4A4A58' }}>/10</div>
                      </div>
                    )}
                  </div>

                  {/* MCQ options */}
                  {qType === 'mcq' && q.options && (
                    <div style={{ marginBottom:12 }}>
                      {q.options.map((opt, oi) => {
                        const letter = opt[0];
                        const selected = answers[qi] === letter;
                        let cls = 'option-btn';
                        if (evaluation) {
                          if (letter === q.answer) cls += ' correct';
                          else if (selected) cls += ' wrong';
                        } else if (selected) cls += ' selected';
                        return (
                          <button key={oi} className={cls} onClick={() => !evaluation && setAnswers(a => ({ ...a, [qi]: letter }))}>
                            {opt}
                          </button>
                        );
                      })}
                      {evaluation && q.explanation && (
                        <div style={{ fontSize:11,color:'#6B7280',marginTop:4,padding:'6px 10px',background:'#161620',borderRadius:2,lineHeight:1.6 }}>
                          💡 {q.explanation}
                        </div>
                      )}
                    </div>
                  )}

                  {/* Fill-in-blank */}
                  {qType === 'fill' && (
                    <div style={{ marginBottom:12 }}>
                      <input
                        value={answers[qi] || ''}
                        onChange={e => setAnswers(a => ({ ...a, [qi]: e.target.value }))}
                        className="field"
                        placeholder={q.hint ? `Hint: ${q.hint}` : 'Fill in the blank...'}
                        disabled={!!evaluation}
                        style={{ fontSize:13 }}
                      />
                      {evaluation && (
                        <div style={{ fontSize:12,color:'#34D399',marginTop:8 }}>
                          ✓ Answer: <span style={{ color:'#E8E6E0' }}>{q.answer}</span>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Short answer */}
                  {qType === 'short' && (
                    <div style={{ marginBottom:12 }}>
                      <textarea
                        value={answers[qi] || ''}
                        onChange={e => setAnswers(a => ({ ...a, [qi]: e.target.value }))}
                        className="field"
                        rows={3}
                        placeholder="Write your answer (2-3 sentences)..."
                        disabled={!!evaluation}
                        style={{ fontSize:12,resize:'vertical' }}
                      />
                      {evaluation && (
                        <div style={{ marginTop:8,padding:'8px 12px',background:'#161620',border:'1px solid #1E3A28',borderRadius:2 }}>
                          <div style={{ fontSize:10,color:'#4A9A68',marginBottom:4,letterSpacing:'.06em' }}>MODEL ANSWER</div>
                          <div style={{ fontSize:12,color:'#C8C6C0',lineHeight:1.6 }}>{q.answer}</div>
                          {q.keywords?.length > 0 && (
                            <div style={{ marginTop:6,display:'flex',gap:4,flexWrap:'wrap' }}>
                              {q.keywords.map((kw, ki) => <span key={ki} className="tag">{kw}</span>)}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {/* Feedback */}
                  {evalResult && (
                    <div style={{ fontSize:12,color:evalResult.correct?'#34D399':'#F87171',padding:'8px 12px',background:evalResult.correct?'rgba(5,150,105,.06)':'rgba(220,38,38,.06)',borderRadius:2,borderLeft:`2px solid ${evalResult.correct?'#059669':'#DC2626'}`,lineHeight:1.6 }}>
                      {evalResult.feedback}
                    </div>
                  )}
                </div>
              );
            })}

            {!evaluation && (
              <button className="btn-primary" style={{ width:'100%',padding:14,fontSize:13,marginTop:8 }} onClick={handleEvaluate} disabled={evalLoading || answeredCount === 0}>
                {evalLoading
                  ? <span className="pulse">⟳ Evaluating your answers…</span>
                  : `⟡ Evaluate ${answeredCount}/${questions.length} Answers`}
              </button>
            )}
          </div>
        )}

        {/* ── 04 Evaluation summary ── */}
        {evaluation && (
          <div style={{ marginTop:32 }} className="fade-in" ref={evalRef}>
            <SectionHeader label="04 — EVALUATION" />

            <div style={{ background:'#0F0F18',border:'1px solid #1E1E28',borderRadius:2,padding:24,marginBottom:16 }}>
              <div style={{ display:'flex',alignItems:'center',gap:32,marginBottom:16 }}>
                <div>
                  <div style={{ fontFamily:"'Syne',sans-serif",fontWeight:800,fontSize:52,color:gradeColor(evaluation.grade),lineHeight:1 }}>{evaluation.grade||'—'}</div>
                  <div style={{ fontSize:10,color:'#4A4A58',letterSpacing:'.08em' }}>GRADE</div>
                </div>
                <div>
                  <div style={{ fontFamily:"'Syne',sans-serif",fontWeight:800,fontSize:52,color:scoreColor((evaluation.totalScore||0)/10),lineHeight:1 }}>{Math.round(evaluation.totalScore||0)}%</div>
                  <div style={{ fontSize:10,color:'#4A4A58',letterSpacing:'.08em' }}>TOTAL SCORE</div>
                </div>
                <div style={{ flex:1,borderLeft:'1px solid #1E1E28',paddingLeft:24 }}>
                  <div style={{ fontSize:13,color:'#C8C6C0',lineHeight:1.8 }}>{evaluation.summary}</div>
                </div>
              </div>
              <div style={{ display:'flex',gap:4,height:6,borderRadius:2,overflow:'hidden' }}>
                {evaluation.scores?.map((s, i) => (
                  <div key={i} style={{ flex:1,background:s.correct?'#059669':'#DC2626',opacity:.8 }} />
                ))}
              </div>
            </div>

            <div style={{ display:'grid',gridTemplateColumns:'repeat(3,1fr)',gap:10 }}>
              <button className="btn-primary" onClick={() => { setQuestions([]); setAnswers({}); setEvaluation(null); setStep(0); setChunks([]); }}>← New session</button>
              <button className="btn-ghost" onClick={() => { setAnswers({}); setEvaluation(null); setStep(2); }}>↺ Retry same Qs</button>
              <button className="btn-ghost" onClick={handleGenerate}>⟡ Regenerate Qs</button>
            </div>
          </div>
        )}

        {/* ── Footer ── */}
        <div style={{ marginTop:48,borderTop:'1px solid #1A1A22',paddingTop:16,display:'flex',justifyContent:'space-between',alignItems:'center',flexWrap:'wrap',gap:8 }}>
          <div style={{ fontSize:11,color:'#3A3A48',letterSpacing:'.06em' }}>
            Built by{' '}
            <span style={{ color:'#7C6AF0',fontWeight:500 }}>Ritika Singh</span>
            {' '}· M.Tech CSE, NIT Allahabad
          </div>
          <div style={{ display:'flex',gap:16,fontSize:11 }}>
            <a href={RESUME_LINKS.github}   target="_blank" rel="noreferrer" style={{ color:'#4A4A58' }}>GitHub</a>
            <a href={RESUME_LINKS.linkedin} target="_blank" rel="noreferrer" style={{ color:'#4A4A58' }}>LinkedIn</a>
            <a href={RESUME_LINKS.leetcode} target="_blank" rel="noreferrer" style={{ color:'#4A4A58' }}>LeetCode</a>
            <span style={{ color:'#2A2A32' }}>RAG + Claude API</span>
          </div>
        </div>

      </div>
    </div>
  );
}

// ─── Small helpers ─────────────────────────────────────────────────────────────
function SectionHeader({ label, badge, extra }) {
  return (
    <div style={{ display:'flex',alignItems:'center',gap:10,marginBottom:14 }}>
      <span style={{ fontFamily:"'Syne',sans-serif",fontWeight:700,fontSize:11,letterSpacing:'.1em',color:'#7C6AF0',whiteSpace:'nowrap' }}>{label}</span>
      <div style={{ flex:1,height:1,background:'#1E1E28' }} />
      {badge && <span className="tag">{badge}</span>}
      {extra}
    </div>
  );
}

function FieldLabel({ children }) {
  return <div style={{ fontSize:10,color:'#4A4A58',letterSpacing:'.08em',marginBottom:8 }}>{children}</div>;
}
