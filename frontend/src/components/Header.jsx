export default function Header({ config }) {
  return (
    <header className="header">
      <div className="header-title">
        <h1>Cross-Layer Speculation</h1>
        <p>LLM Agent Serving Research Prototype</p>
      </div>
      {config && (
        <div className="header-badge" title="Configuration reported by GET /api/config">
          <span className="badge">joint budget: {config.joint_budget}</span>
          <span className="badge badge-warn">tokens: {config.token_speculation}</span>
        </div>
      )}
    </header>
  );
}
