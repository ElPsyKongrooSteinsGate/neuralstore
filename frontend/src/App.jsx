import { useEffect, useState } from 'react'
import './App.css'

const API_BASE = import.meta.env.VITE_API_URL || '/api'

async function api(path, options) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options?.headers || {}) },
    ...options,
  })

  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }))
    throw new Error(typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail))
  }

  if (response.status === 204) return null
  return response.json()
}

function Icon({ name }) {
  const paths = {
    grid: 'M4 4h6v6H4zm10 0h6v6h-6zM4 14h6v6H4zm10 0h6v6h-6z',
    search: 'M10.5 18a7.5 7.5 0 1 1 5.3-12.8A7.5 7.5 0 0 1 10.5 18zm5.3-2.2L21 21',
    plus: 'M12 5v14M5 12h14',
    database: 'M12 3c5 0 9 1.8 9 4s-4 4-9 4-9-1.8-9-4 4-4 9-4zm-9 4v5c0 2.2 4 4 9 4s9-1.8 9-4V7zm0 5v5c0 2.2 4 4 9 4s9-1.8 9-4v-5',
  }
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path d={paths[name]} />
    </svg>
  )
}

function humanize(value) {
  return String(value)
    .replace(/_/g, ' ')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/\b\w/g, (letter) => letter.toUpperCase())
}

function primitiveText(value) {
  if (value === null) return 'None'
  if (value === true) return 'Yes'
  if (value === false) return 'No'
  if (typeof value === 'number') return String(value)
  return String(value)
}

function flattenRecord(value, prefix = '', depth = 0) {
  if (depth > 3) return []
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    return Object.entries(value).flatMap(([key, child]) => {
      const nextPrefix = prefix ? `${prefix} · ${humanize(key)}` : humanize(key)
      if (child && typeof child === 'object') return flattenRecord(child, nextPrefix, depth + 1)
      return [{ label: nextPrefix, value: primitiveText(child) }]
    })
  }
  if (Array.isArray(value)) {
    return value.map((child, index) => ({
      label: prefix ? `${prefix} · Item ${index + 1}` : `Item ${index + 1}`,
      value: child && typeof child === 'object' ? flattenRecord(child, '', depth + 1).map((item) => `${item.label}: ${item.value}`).join(' · ') : primitiveText(child),
    }))
  }
  return [{ label: prefix || 'Value', value: primitiveText(value) }]
}

function RecordDetails({ record, limit }) {
  const fields = flattenRecord(record)
  const visibleFields = typeof limit === 'number' ? fields.slice(0, limit) : fields
  if (!visibleFields.length) return <div className="record-empty">No fields</div>

  return (
    <div className="record-details">
      {visibleFields.map((field, index) => (
        <div className="record-field" key={`${field.label}-${index}`}>
          <span>{field.label}</span>
          <strong>{field.value}</strong>
        </div>
      ))}
      {limit && fields.length > limit && <span className="more-fields">+{fields.length - limit} more</span>}
    </div>
  )
}

function App() {
  const [health, setHealth] = useState(null)
  const [records, setRecords] = useState([])
  const [searchMode, setSearchMode] = useState('neural')
  const [query, setQuery] = useState('{"role":"engineer"}')
  const [semanticQuery, setSemanticQuery] = useState('Find someone who builds distributed systems')
  const [topK, setTopK] = useState(5)
  const [searchResults, setSearchResults] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [recordId, setRecordId] = useState('')
  const [recordJson, setRecordJson] = useState('{\n  "name": "Ada",\n  "role": "engineer",\n  "focus": "distributed systems"\n}')

  async function refresh() {
    setLoading(true)
    setError('')
    try {
      const [nextHealth, nextRecords] = await Promise.all([
        api('/health'),
        api('/records'),
      ])
      setHealth(nextHealth)
      setRecords(nextRecords)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { refresh() }, [])

  async function insertRecord(event) {
    event.preventDefault()
    setLoading(true)
    setError('')
    try {
      await api('/records', {
        method: 'POST',
        body: JSON.stringify({ id: recordId, record: JSON.parse(recordJson) }),
      })
      setRecordId('')
      await refresh()
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function deleteRecord(id) {
    setLoading(true)
    setError('')
    try {
      await api(`/records/${encodeURIComponent(id)}`, { method: 'DELETE' })
      await refresh()
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function runSearch(event) {
    event.preventDefault()
    setLoading(true)
    setError('')
    try {
      let result
      if (searchMode === 'semantic') {
        result = await api('/search/semantic', {
          method: 'POST',
          body: JSON.stringify({ query: semanticQuery, top_k: topK }),
        })
      } else if (searchMode === 'hybrid') {
        let neuralQuery = query
        try { neuralQuery = JSON.parse(query) } catch { /* retain text query */ }
        result = await api('/search/hybrid', {
          method: 'POST',
          body: JSON.stringify({
            query: neuralQuery,
            neural_query: neuralQuery,
            semantic_query: semanticQuery,
            top_k: topK,
          }),
        })
      } else {
        let parsed = query
        try { parsed = JSON.parse(query) } catch { parsed = query }
        result = await api('/search/neural', {
          method: 'POST',
          body: JSON.stringify({ query: parsed, top_k: topK, latent_weight: 0.8 }),
        })
      }
      setSearchResults(result)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">NS</div>
          <div><strong>NeuralStore</strong><span>Memory console</span></div>
        </div>
        <nav>
          <button className="nav-item active"><Icon name="grid" /> Overview</button>
          <button className="nav-item" onClick={() => document.querySelector('#search')?.scrollIntoView()}><Icon name="search" /> Search</button>
          <button className="nav-item" onClick={() => document.querySelector('#records')?.scrollIntoView()}><Icon name="database" /> Records</button>
        </nav>
        <div className="sidebar-status">
          <span className={health ? 'status-dot online' : 'status-dot'} />
          {health ? 'API connected' : 'Connecting'}
        </div>
      </aside>

      <main>
        <header className="topbar">
          <div>
            <p className="eyebrow">Workspace / Production</p>
            <h1>Memory overview</h1>
          </div>
          <button className="outline-button" onClick={refresh} disabled={loading}>Refresh</button>
        </header>

        {error && <div className="alert">{error}</div>}

        <section className="stats-grid">
          <article className="stat-card"><span>Records</span><strong>{health?.record_count ?? records.length}</strong><small>in memory</small></article>
          <article className="stat-card"><span>Semantic engine</span><strong>{health?.semantic_transformer_enabled ? 'MiniLM' : 'Hash'}</strong><small>embedding mode</small></article>
          <article className="stat-card"><span>API status</span><strong>{health ? 'Healthy' : 'Offline'}</strong><small>port 8001</small></article>
        </section>

        <section className="content-grid">
          <div className="panel search-panel" id="search">
            <div className="panel-header">
              <div><p className="eyebrow">Retrieval</p><h2>Search records</h2></div>
              <div className="segmented">
                {['neural', 'semantic', 'hybrid'].map(mode => (
                  <button key={mode} className={searchMode === mode ? 'active' : ''} onClick={() => setSearchMode(mode)}>{mode}</button>
                ))}
              </div>
            </div>

            <form onSubmit={runSearch}>
              {searchMode !== 'semantic' && (
                <label>Structured / neural query<textarea value={query} onChange={e => setQuery(e.target.value)} rows={3} /></label>
              )}
              {searchMode !== 'neural' && (
                <label>Natural-language query<input value={semanticQuery} onChange={e => setSemanticQuery(e.target.value)} /></label>
              )}
              <div className="form-row">
                <label>Results<input type="number" min="1" max="100" value={topK} onChange={e => setTopK(Number(e.target.value))} /></label>
                <button className="primary-button" type="submit" disabled={loading}>Run search</button>
              </div>
            </form>

            <div className="results">
              {searchResults.length === 0 ? (
                <div className="empty-state">Run a search to see ranked results.</div>
              ) : searchResults.map((item, index) => (
                <article className="result-card" key={item.id || index}>
                  <div className="result-rank">{index + 1}</div>
                  <div className="result-body"><strong>{item.id}</strong><pre>{JSON.stringify(item.record, null, 2)}</pre></div>
                  <div className="score">{Number(item.score).toFixed(4)}</div>
                </article>
              ))}
            </div>
          </div>

          <div className="panel add-panel">
            <div className="panel-header"><div><p className="eyebrow">Ingestion</p><h2>Add record</h2></div></div>
            <form onSubmit={insertRecord}>
              <label>Record ID<input value={recordId} onChange={e => setRecordId(e.target.value)} placeholder="api-user-1" required /></label>
              <label>JSON record<textarea value={recordJson} onChange={e => setRecordJson(e.target.value)} rows={9} /></label>
              <button className="primary-button" type="submit" disabled={loading}><Icon name="plus" /> Add record</button>
            </form>
          </div>
        </section>

        <section className="panel records-panel" id="records">
          <div className="panel-header"><div><p className="eyebrow">Stored data</p><h2>All records</h2></div><span className="count-badge">{records.length}</span></div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>ID</th><th>Record</th><th></th></tr></thead>
              <tbody>{records.map(item => (
                <tr key={item.id}><td><code>{item.id}</code></td><td><RecordDetails record={item.record} limit={3} /></td><td><button className="delete-button" onClick={() => deleteRecord(item.id)}>Delete</button></td></tr>
              ))}</tbody>
            </table>
            {records.length === 0 && <div className="empty-state">No records in the store.</div>}
          </div>
        </section>
      </main>
    </div>
  )
}

export default App
