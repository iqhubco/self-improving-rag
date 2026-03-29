import MetricCard from './MetricCard';
import type { Iteration, Metrics } from '../mockData';

interface MetricsTabProps {
  iterations: Iteration[];
}

const metricConfigs: {
  name: string;
  metricKey: keyof Metrics;
  color: string;
  lowerIsBetter?: boolean;
}[] = [
  { name: 'Hallucination Rate', metricKey: 'hallucinationRate', color: '#ef4444', lowerIsBetter: true },
  { name: 'Recall@1', metricKey: 'recallAt1', color: '#8b5cf6' },
  { name: 'Recall@5', metricKey: 'recallAt5', color: '#3b82f6' },
  { name: 'Faithfulness', metricKey: 'faithfulness', color: '#22c55e' },
  { name: 'Answer Relevance', metricKey: 'answerRelevance', color: '#eab308' },
  { name: 'Context Relevance', metricKey: 'contextRelevance', color: '#f97316' },
];

export default function MetricsTab({ iterations }: MetricsTabProps) {
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {metricConfigs.map((config) => (
        <MetricCard
          key={config.metricKey}
          name={config.name}
          metricKey={config.metricKey}
          color={config.color}
          lowerIsBetter={config.lowerIsBetter}
          iterations={iterations}
        />
      ))}
    </div>
  );
}
