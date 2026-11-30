import { useEffect, useState } from "react";
import "./App.css";
import Header from "./components/Header";
import QueryForm from "./components/QueryForm";
import ErrorBanner from "./components/ErrorBanner";
import AgentResponse from "./components/AgentResponse";
import SchedulerPanel from "./components/SchedulerPanel";
import ExecutionPanel from "./components/ExecutionPanel";
import SpeculationPanel from "./components/SpeculationPanel";
import ToolsPanel from "./components/ToolsPanel";
import { getConfig, queryAgent, ApiError } from "./services/api";

export default function App() {
  const [config, setConfig] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    getConfig()
      .then(setConfig)
      .catch(() => setConfig(null)); // header badge is optional; silently degrade
  }, []);

  async function handleSubmit(query) {
    setLoading(true);
    setError(null);
    try {
      const data = await queryAgent(query);
      setResult(data);
    } catch (err) {
      setResult(null);
      setError(err instanceof ApiError ? err.message : "Unexpected error. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <Header config={config} />

      <main className="main">
        <QueryForm onSubmit={handleSubmit} loading={loading} />
        <ErrorBanner message={error} />

        {loading && <div className="loading-indicator">Running query through the C4 scheduler...</div>}

        {result && !loading && (
          <div className="results">
            <AgentResponse result={result} />
            <div className="results-grid">
              <SchedulerPanel scheduler={result.scheduler} />
              <ExecutionPanel execution={result.execution} />
            </div>
            <SpeculationPanel speculation={result.speculation} />
            <ToolsPanel tools={result.tools} />
          </div>
        )}
      </main>

      <footer className="footer">
        Research prototype - mock tools, CPU timing, deterministic rule-based predictors.
        Token speculation is <strong>simulated</strong>, not real speculative decoding.
      </footer>
    </div>
  );
}
