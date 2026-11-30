const STATUS_LABELS = {
  hit: "HIT",
  miss: "MISS",
  executed: "EXECUTED",
};

export default function ToolsPanel({ tools }) {
  return (
    <section className="panel">
      <h2>Tool Execution</h2>
      <ul className="tools-list">
        {tools.map((tool) => (
          <li key={tool.step} className="tools-list-item">
            <span className="tool-step">#{tool.step}</span>
            <span className="tool-name">{tool.name}</span>
            <span className={`tool-status tool-status-${tool.status}`}>
              {STATUS_LABELS[tool.status] || tool.status}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}
