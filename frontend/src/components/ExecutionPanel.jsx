export default function ExecutionPanel({ execution }) {
  return (
    <section className="panel">
      <h2>Execution</h2>
      <dl className="stat-grid">
        <div>
          <dt>Latency</dt>
          <dd>{execution.latency_ms?.toFixed(1)} ms</dd>
        </div>
        <div>
          <dt>Tool Wait</dt>
          <dd>{execution.tool_wait_ms?.toFixed(1)} ms</dd>
        </div>
      </dl>
    </section>
  );
}
