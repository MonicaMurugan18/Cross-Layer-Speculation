const DECISION_LABELS = {
  token_only: "TOKEN ONLY",
  action_only: "ACTION ONLY",
  both: "BOTH",
  none: "NONE",
};

export default function SchedulerPanel({ scheduler }) {
  return (
    <section className="panel">
      <h2>Scheduler (C4 Joint Budget)</h2>
      <div className={`decision-pill decision-${scheduler.decision}`}>
        {DECISION_LABELS[scheduler.decision] || scheduler.decision}
      </div>
      <dl className="stat-grid">
        <div>
          <dt>Token Budget</dt>
          <dd>{scheduler.token_budget}</dd>
        </div>
        <div>
          <dt>Action Budget</dt>
          <dd>{scheduler.action_budget}</dd>
        </div>
        <div>
          <dt>Joint Budget</dt>
          <dd>{scheduler.joint_budget}</dd>
        </div>
      </dl>
    </section>
  );
}
