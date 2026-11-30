export default function AgentResponse({ result }) {
  return (
    <section className="panel">
      <h2>Agent Response</h2>
      <div className="answer-text">{result.answer || "(no answer)"}</div>
      <div className="answer-meta">
        <span>query: <code>{result.query}</code></span>
        {result.workload_id && <span>workload: <code>{result.workload_id}</code></span>}
        <span>complexity: <code>{result.complexity}</code></span>
      </div>
    </section>
  );
}
