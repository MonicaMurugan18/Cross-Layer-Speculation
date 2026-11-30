export default function SpeculationPanel({ speculation }) {
  return (
    <div className="speculation-panels">
      <section className="panel">
        <h2>Action Speculation</h2>
        <dl className="stat-grid">
          <div>
            <dt>Attempts</dt>
            <dd>{speculation.action_attempts}</dd>
          </div>
          <div>
            <dt>Hits</dt>
            <dd className="stat-good">{speculation.action_hits}</dd>
          </div>
          <div>
            <dt>Misses</dt>
            <dd className="stat-bad">{speculation.action_misses}</dd>
          </div>
        </dl>
      </section>

      <section className="panel">
        <h2>
          Token Speculation <span className="simulated-tag">SIMULATED</span>
        </h2>
        <dl className="stat-grid">
          <div>
            <dt>Drafted</dt>
            <dd>{speculation.token_drafted_simulated}</dd>
          </div>
          <div>
            <dt>Accepted</dt>
            <dd className="stat-good">{speculation.token_accepted_simulated}</dd>
          </div>
        </dl>
      </section>
    </div>
  );
}
