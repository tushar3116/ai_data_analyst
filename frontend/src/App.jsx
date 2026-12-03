import React, { useEffect, useRef, useState } from 'react';
import axios from 'axios';
import MarkdownText from './components/MarkdownText.jsx';
import { normalizeChatAnswer } from './utils/formatChat.js';

const API_BASE_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '');

const SUGGESTED_QUESTIONS = [
  'What are the main insights from this dataset?',
  'Show missing values in every column.',
  'Are there any outliers in numeric columns?',
  'Show the top 5 rows or categories by the main numeric column.',
];

const CATEGORY_LABELS = {
  data_error: 'Data Error',
  statistical_observation: 'Observation',
  dataset_characteristic: 'Characteristic',
};

export default function App() {
  const fileInputRef = useRef(null);
  const messagesEndRef = useRef(null);

  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState('');
  const [auditData, setAuditData] = useState(null);
  const [activeTab, setActiveTab] = useState('audit');
  const [copiedId, setCopiedId] = useState('');

  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState('');
  const [chatLoading, setChatLoading] = useState(false);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, chatLoading]);

  const handleCopy = async (text, id) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(''), 1500);
    } catch {
      // Clipboard API may be blocked in non-HTTPS contexts
    }
  };

  const uploadFile = async (file) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.csv')) {
      setUploadError('Please select a valid .csv file.');
      return;
    }

    const formData = new FormData();
    formData.append('file', file);

    setUploading(true);
    setUploadError('');

    try {
      const response = await axios.post(`${API_BASE_URL}/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setAuditData(response.data);
      setActiveTab('audit');
      setMessages([
        {
          role: 'assistant',
          content: `Loaded **${response.data.filename}** (${response.data.row_count} rows × ${response.data.column_count} columns). Ask me anything about this dataset!`,
          executedCode: [],
        },
      ]);
    } catch (err) {
      const rawDetail = err.response?.data?.detail;
      const detail =
        (typeof rawDetail === 'string' && rawDetail) ||
        err.message ||
        'Failed to upload CSV. Confirm the FastAPI server is running on port 8000.';
      setUploadError(detail);
    } finally {
      setUploading(false);
    }
  };

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      uploadFile(file);
    }
    event.target.value = '';
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      uploadFile(file);
    }
  };

  const sendQuestion = async (textToSend) => {
    const trimmed = (textToSend ?? question).trim();
    if (!trimmed || !auditData || chatLoading) return;

    const historyPayload = messages
      .filter((m) => (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string')
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }));

    const userMsg = { role: 'user', content: trimmed };
    setMessages((prev) => [...prev, userMsg]);
    setQuestion('');
    setChatLoading(true);

    try {
      const response = await axios.post(`${API_BASE_URL}/chat`, {
        question: trimmed,
        history: historyPayload,
      });
      const cleanAnswer =
        normalizeChatAnswer(response.data?.answer) ||
        'I analyzed the dataset, but no text summary was returned.';
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: cleanAnswer,
          executedCode: Array.isArray(response.data?.executed_code)
            ? response.data.executed_code
            : [],
        },
      ]);
    } catch (err) {
      const rawDetail = err.response?.data?.detail;
      const detail =
        (typeof rawDetail === 'string' && rawDetail) ||
        err.message ||
        'Failed to get an answer from the analyst agent.';
      setMessages((prev) => [...prev, { role: 'error', content: detail }]);
    } finally {
      setChatLoading(false);
    }
  };

  const handleChatSubmit = (event) => {
    event.preventDefault();
    sendQuestion();
  };

  const totalMissing = auditData
    ? Object.values(auditData.audit_stats?.missing_counts || {}).reduce(
        (sum, count) => sum + Number(count || 0),
        0
      )
    : 0;

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <h1>AI Data Analyst</h1>
          <p>CSV Error Auditor (RAG + Pandas) &amp; Conversational DataFrame Analyst</p>
        </div>
        <div className="upload-controls">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv"
            className="file-input-hidden"
            onChange={handleFileChange}
          />
          <button
            type="button"
            className="btn btn-primary"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {uploading ? 'Auditing CSV...' : auditData ? 'Upload New CSV' : 'Upload CSV File'}
          </button>
        </div>
      </header>

      {uploadError && (
        <div className="banner banner-error" role="alert">
          <strong>Upload Error:</strong> {uploadError}
        </div>
      )}
      {auditData?.warning && (
        <div className="banner banner-warning" role="status">
          <strong>Audit Notice:</strong> {auditData.warning}
        </div>
      )}

      {!auditData ? (
        <div
          className={`dropzone ${isDragging ? 'dragging' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
        >
          <h2>{uploading ? 'Analyzing your CSV dataset...' : 'Drop a CSV file here to start'}</h2>
          <p>
            Automatically scans for missing values, duplicates, malformed numbers/dates, and
            outliers, retrieves cleaning rules via ChromaDB, and unlocks natural-language Q&amp;A.
          </p>
          <button type="button" className="btn btn-secondary" disabled={uploading}>
            {uploading ? 'Scanning & Auditing...' : 'Choose .csv file'}
          </button>
        </div>
      ) : (
        <>
          <section className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Dataset</div>
              <div className="kpi-value" title={auditData.filename}>
                {auditData.filename}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Rows</div>
              <div className="kpi-value">{auditData.row_count}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Columns</div>
              <div className="kpi-value">{auditData.column_count}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Missing Cells</div>
              <div className="kpi-value">{totalMissing}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Duplicate Rows</div>
              <div className="kpi-value">{auditData.audit_stats?.duplicate_rows ?? 0}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Audit Engine</div>
              <div className="kpi-value" style={{ fontSize: '0.95rem' }}>
                {auditData.ai_mode === 'gemini_rag' ? 'Gemini + ChromaDB' : 'Pandas Fallback'}
              </div>
            </div>
          </section>

          <main className="workspace-grid">
            <section className="panel">
              <div className="panel-header">
                <h2>Dataset Inspection</h2>
                <div className="tab-group">
                  <button
                    type="button"
                    className={`tab-btn ${activeTab === 'audit' ? 'active' : ''}`}
                    onClick={() => setActiveTab('audit')}
                  >
                    Audit &amp; Fixes ({auditData.issues.length})
                  </button>
                  <button
                    type="button"
                    className={`tab-btn ${activeTab === 'preview' ? 'active' : ''}`}
                    onClick={() => setActiveTab('preview')}
                  >
                    Preview ({auditData.preview.length} rows)
                  </button>
                  <button
                    type="button"
                    className={`tab-btn ${activeTab === 'rules' ? 'active' : ''}`}
                    onClick={() => setActiveTab('rules')}
                  >
                    RAG Rules ({auditData.retrieved_rules.length})
                  </button>
                </div>
              </div>

              <div className="panel-body">
                {activeTab === 'audit' && (
                  <>
                    <div className="summary-box">
                      <MarkdownText content={auditData.summary} />
                    </div>

                    {auditData.issues.length === 0 ? (
                      <p style={{ color: 'var(--success)', fontWeight: 600 }}>
                        No data quality errors or anomalies were found in this CSV.
                      </p>
                    ) : (
                      <div className="issues-list">
                        {auditData.issues.map((issue, idx) => {
                          const sev = ['high', 'medium', 'low', 'info'].includes(
                            String(issue.severity).toLowerCase()
                          )
                            ? String(issue.severity).toLowerCase()
                            : 'medium';
                          const catLabel =
                            CATEGORY_LABELS[issue.category] || 'Finding';
                          return (
                            <article key={idx} className="issue-card">
                              <div className="issue-top">
                                <span className="issue-title">
                                  {idx + 1}. {issue.title}
                                </span>
                                <div className="badge-row">
                                  <span className={`badge badge-${sev}`}>{sev}</span>
                                  <span className="badge badge-category">{catLabel}</span>
                                  {issue.column && (
                                    <span className="badge badge-meta">col: {issue.column}</span>
                                  )}
                                  {issue.affected_count !== null &&
                                    issue.affected_count !== undefined && (
                                      <span className="badge badge-meta">
                                        affected: {issue.affected_count}
                                        {issue.missing_percentage !== null &&
                                        issue.missing_percentage !== undefined
                                          ? ` (${issue.missing_percentage}%)`
                                          : ''}
                                      </span>
                                    )}
                                  {issue.rule_applied && (
                                    <span className="badge badge-meta">{issue.rule_applied}</span>
                                  )}
                                </div>
                              </div>
                              {issue.why_detected && (
                                <p className="issue-why">
                                  <strong>Why detected:</strong> {issue.why_detected}
                                </p>
                              )}
                              <p className="issue-desc">{issue.description}</p>
                              {issue.pandas_command && (
                                <div className="code-block-wrap">
                                  <div className="code-block-header">
                                    <span>Pandas Command</span>
                                    <button
                                      type="button"
                                      className="btn btn-secondary btn-xs"
                                      onClick={() =>
                                        handleCopy(issue.pandas_command, `issue-${idx}`)
                                      }
                                    >
                                      {copiedId === `issue-${idx}` ? 'Copied!' : 'Copy'}
                                    </button>
                                  </div>
                                  <pre className="code-block">{issue.pandas_command}</pre>
                                </div>
                              )}
                            </article>
                          );
                        })}
                      </div>
                    )}

                    {auditData.full_cleaning_script && (
                      <>
                        <h3 className="section-heading">Combined Cleaning Script</h3>
                        <div className="code-block-wrap">
                          <div className="code-block-header">
                            <span>Python / Pandas</span>
                            <button
                              type="button"
                              className="btn btn-secondary btn-xs"
                              onClick={() =>
                                handleCopy(auditData.full_cleaning_script, 'full-script')
                              }
                            >
                              {copiedId === 'full-script' ? 'Copied!' : 'Copy Script'}
                            </button>
                          </div>
                          <pre className="code-block">{auditData.full_cleaning_script}</pre>
                        </div>
                      </>
                    )}
                  </>
                )}

                {activeTab === 'preview' && (
                  auditData.preview.length === 0 ? (
                    <p className="empty-state">No rows available to preview in this CSV file.</p>
                  ) : (
                    <div className="table-scroll">
                      <table className="data-table">
                        <thead>
                          <tr>
                            {auditData.columns.map((col) => (
                              <th key={col}>
                                {col}
                                <span className="col-type">
                                  {auditData.dtypes[col]} ·{' '}
                                  {auditData.audit_stats?.missing_counts?.[col] ?? 0} null
                                </span>
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {auditData.preview.map((row, rowIdx) => (
                            <tr key={rowIdx}>
                              {auditData.columns.map((col) => {
                                const val = row[col];
                                const isNull = val === null || val === undefined || val === '';
                                return (
                                  <td
                                    key={col}
                                    className={isNull ? 'null-cell' : ''}
                                    title={String(val ?? '')}
                                  >
                                    {isNull ? 'null' : String(val)}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )
                )}

                {activeTab === 'rules' && (
                  <div className="rules-list">
                    <p style={{ margin: '0 0 8px', color: 'var(--text-muted)', fontSize: '0.85rem' }}>
                      Retrieval mode: <strong>{auditData.retrieval_mode}</strong>
                    </p>
                    {auditData.retrieved_rules.length === 0 ? (
                      <p className="empty-state">
                        No cleaning rules were triggered because no data anomalies were detected.
                      </p>
                    ) : (
                      auditData.retrieved_rules.map((rule, idx) => (
                        <div key={idx} className="rule-card">
                          <div>
                            <strong>{rule.rule_id}</strong> — {rule.title}
                          </div>
                          <p style={{ margin: '6px 0 0', color: '#cbd5e1', whiteSpace: 'pre-wrap' }}>
                            {rule.content}
                          </p>
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>
            </section>

            <section className="panel chat-panel">
              <div className="panel-header">
                <h2>Conversational Analyst</h2>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  Pandas DataFrame Agent
                </span>
              </div>

              <div className="chat-messages">
                {messages.map((msg, idx) => (
                  <div
                    key={idx}
                    className={`msg ${
                      msg.role === 'user'
                        ? 'msg-user'
                        : msg.role === 'error'
                        ? 'msg-error'
                        : 'msg-assistant'
                    }`}
                  >
                    {msg.role === 'assistant' ? (
                      <MarkdownText content={normalizeChatAnswer(msg.content)} />
                    ) : (
                      <div>{normalizeChatAnswer(msg.content)}</div>
                    )}
                    {msg.executedCode && msg.executedCode.length > 0 && (
                      <details className="msg-code-details">
                        <summary>View executed Pandas code ({msg.executedCode.length})</summary>
                        <pre className="code-block" style={{ marginTop: 6 }}>
                          {msg.executedCode.join('\n\n')}
                        </pre>
                      </details>
                    )}
                  </div>
                ))}

                {messages.length <= 1 && (
                  <div className="chat-empty">
                    Try a starter question:
                    <div className="prompt-chips">
                      {SUGGESTED_QUESTIONS.map((q) => (
                        <button
                          key={q}
                          type="button"
                          className="chip-btn"
                          onClick={() => sendQuestion(q)}
                          disabled={chatLoading}
                        >
                          {q}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {chatLoading && (
                  <div className="msg msg-assistant chat-loading">
                    <span className="pulse-dot" /> Running Pandas computations...
                  </div>
                )}
                <div ref={messagesEndRef} />
              </div>

              <form className="chat-form" onSubmit={handleChatSubmit}>
                <input
                  type="text"
                  className="chat-input"
                  placeholder="Ask a question about your CSV data..."
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  disabled={chatLoading}
                />
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={chatLoading || !question.trim()}
                >
                  {chatLoading ? 'Thinking...' : 'Ask'}
                </button>
              </form>
            </section>
          </main>
        </>
      )}
    </div>
  );
}
