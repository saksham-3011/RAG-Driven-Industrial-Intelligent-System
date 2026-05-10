import { useState, useRef, useEffect } from 'react'
import './App.css'

const API = 'http://localhost:8000/api'

function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [pdfToast, setPdfToast] = useState(null)
  const [csvToast, setCsvToast] = useState(null)
  const messagesEndRef = useRef(null)

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  // -------- CHAT --------
  const sendMessage = async (e) => {
    e.preventDefault()
    if (!input.trim() || loading) return

    const userMsg = input.trim()
    setInput('')
    setMessages(prev => [...prev, { role: 'user', content: userMsg }])
    setLoading(true)

    try {
      const res = await fetch(`${API}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: userMsg })
      })
      const data = await res.json()
      setMessages(prev => [...prev, { role: 'assistant', content: data.response }])
    } catch {
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: '⚠️ Could not reach the server. Make sure the backend is running on port 8000.'
      }])
    }

    setLoading(false)
  }

  const handleHintClick = (text) => {
    setInput(text)
  }

  // -------- UPLOADS --------
  const handlePdfUpload = async (e) => {
    const file = e.target.files[0]
    if (!file) return

    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await fetch(`${API}/upload/pdf`, { method: 'POST', body: formData })
      const data = await res.json()
      setPdfToast({ type: data.success ? 'success' : 'error', message: data.message })
    } catch {
      setPdfToast({ type: 'error', message: 'Upload failed. Is the backend running?' })
    }

    e.target.value = ''
    setTimeout(() => setPdfToast(null), 5000)
  }

  const handleCsvUpload = async (e) => {
    const file = e.target.files[0]
    if (!file) return

    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await fetch(`${API}/upload/csv`, { method: 'POST', body: formData })
      const data = await res.json()
      setCsvToast({ type: data.success ? 'success' : 'error', message: data.message })
    } catch {
      setCsvToast({ type: 'error', message: 'Upload failed. Is the backend running?' })
    }

    e.target.value = ''
    setTimeout(() => setCsvToast(null), 5000)
  }

  return (
    <div className="app">

      {/* ==================== SIDEBAR ==================== */}
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="sidebar-brand-icon">⚙️</div>
          <div>
            <h2>Maintenance AI</h2>
            <span>Knowledge & Analytics</span>
          </div>
        </div>

        <div className="sidebar-section-label">Data Sources</div>

        {/* PDF Upload */}
        <div className="upload-card">
          <div className="upload-card-header">
            <div className="upload-card-icon pdf">📄</div>
            <div>
              <h3>Maintenance PDFs</h3>
              <p>Add manuals to the knowledge base</p>
            </div>
          </div>
          <div className="upload-dropzone">
            <input type="file" accept=".pdf" onChange={handlePdfUpload} />
            <div className="upload-dropzone-text">Click to upload PDF</div>
            <div className="upload-dropzone-hint">Indexed for RAG retrieval</div>
          </div>
          {pdfToast && (
            <div className={`toast ${pdfToast.type}`}>
              {pdfToast.type === 'success' ? '✓' : '✗'} {pdfToast.message}
            </div>
          )}
        </div>

        {/* CSV Upload */}
        <div className="upload-card">
          <div className="upload-card-header">
            <div className="upload-card-icon csv">📊</div>
            <div>
              <h3>Sensor Data</h3>
              <p>Upload CSV for anomaly detection</p>
            </div>
          </div>
          <div className="upload-dropzone">
            <input type="file" accept=".csv" onChange={handleCsvUpload} />
            <div className="upload-dropzone-text">Click to upload CSV</div>
            <div className="upload-dropzone-hint">Requires 5 sensor columns</div>
          </div>
          {csvToast && (
            <div className={`toast ${csvToast.type}`}>
              {csvToast.type === 'success' ? '✓' : '✗'} {csvToast.message}
            </div>
          )}
        </div>
      </aside>

      {/* ==================== MAIN ==================== */}
      <div className="main">
        <div className="header">
          <div className="header-content">
            <h1>🔧 Industrial Maintenance AI</h1>
            <p>Intelligent diagnostics powered by RAG & predictive analytics</p>
            <div className="status-badge">
              <span className="status-dot"></span>
              System Online
            </div>
          </div>
        </div>

        <div className="messages">
          {messages.length === 0 && !loading && (
            <div className="welcome">
              <div className="welcome-glow">🔧</div>
              <h2>How can I help?</h2>
              <p>
                Ask about machine health, anomaly detection, or search through maintenance documentation.
              </p>
              <div className="welcome-hints">
                <div className="welcome-hint" onClick={() => handleHintClick('What is the current anomaly rate?')}>
                  📊 Anomaly rate
                </div>
                <div className="welcome-hint" onClick={() => handleHintClick('What causes high torque in machines?')}>
                  🔍 High torque causes
                </div>
                <div className="welcome-hint" onClick={() => handleHintClick('Give me a machine health summary')}>
                  🏥 Health summary
                </div>
              </div>
            </div>
          )}

          {messages.map((msg, i) => (
            <div key={i} className={`message ${msg.role}`}>
              <div className="message-sender">
                {msg.role === 'user' ? 'You' : 'AI Assistant'}
              </div>
              <div className="message-bubble">{msg.content}</div>
            </div>
          ))}

          {loading && (
            <div className="message assistant">
              <div className="message-sender">AI Assistant</div>
              <div className="message-bubble">
                <div className="loading-dots">
                  <span></span><span></span><span></span>
                </div>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        <div className="input-area">
          <form onSubmit={sendMessage}>
            <div className="input-wrapper">
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask about machine health, maintenance, or anomalies..."
                disabled={loading}
              />
              <button type="submit" className="send-btn" disabled={loading || !input.trim()}>
                ➤
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  )
}

export default App
