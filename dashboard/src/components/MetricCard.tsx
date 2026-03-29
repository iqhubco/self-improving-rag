import { Area, AreaChart, ResponsiveContainer } from 'recharts';
import type { Metrics } from '../mockData';

interface MetricCardProps {
  name: string;
  metricKey: keyof Metrics;
  color: string;
  lowerIsBetter?: boolean;
  iterations: { number: number; metrics: Metrics }[];
}

export default function MetricCard({
  name,
  metricKey,
  color,
  lowerIsBetter = false,
  iterations,
}: MetricCardProps) {
  const data = iterations.map((iter) => ({
    iteration: iter.number,
    value: iter.metrics[metricKey],
  }));

  const current = data[data.length - 1]?.value ?? 0;
  const baseline = data[0]?.value ?? 0;
  const diff = current - baseline;
  const pctChange = baseline !== 0 ? (diff / baseline) * 100 : 0;

  const isImproving = lowerIsBetter ? diff < 0 : diff > 0;
  const changeColor = isImproving ? 'text-green-600' : 'text-red-600';
  const arrow = isImproving ? (lowerIsBetter ? '↓' : '↑') : lowerIsBetter ? '↑' : '↓';

  return (
    <div className="rounded-lg border border-gray-200 bg-white p-4">
      <div className="mb-1 text-sm font-medium text-gray-500">{name}</div>
      <div className="flex items-end justify-between">
        <div>
          <span className="text-3xl font-bold text-gray-900">
            {(current * 100).toFixed(1)}%
          </span>
          {data.length > 1 && (
            <span className={`ml-2 text-sm font-medium ${changeColor}`}>
              {arrow} {Math.abs(pctChange).toFixed(1)}%
            </span>
          )}
        </div>
      </div>
      <div className="mt-3 h-12">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data}>
            <defs>
              <linearGradient id={`gradient-${metricKey}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor={color} stopOpacity={0.3} />
                <stop offset="95%" stopColor={color} stopOpacity={0} />
              </linearGradient>
            </defs>
            <Area
              type="monotone"
              dataKey="value"
              stroke={color}
              strokeWidth={2}
              fill={`url(#gradient-${metricKey})`}
              dot={false}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
