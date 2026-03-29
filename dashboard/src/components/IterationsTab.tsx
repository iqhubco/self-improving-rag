import { useState } from 'react';
import type { Iteration, Metrics } from '../mockData';

interface IterationsTabProps {
  iterations: Iteration[];
}

const metricLabels: { key: keyof Metrics; label: string }[] = [
  { key: 'hallucinationRate', label: 'Hallucination' },
  { key: 'recallAt1', label: 'Recall@1' },
  { key: 'recallAt5', label: 'Recall@5' },
  { key: 'faithfulness', label: 'Faithfulness' },
  { key: 'answerRelevance', label: 'Answer Relevance' },
  { key: 'contextRelevance', label: 'Context Relevance' },
];

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export default function IterationsTab({ iterations }: IterationsTabProps) {
  const [expandedIndex, setExpandedIndex] = useState<number | null>(null);

  const sorted = [...iterations].sort((a, b) => b.number - a.number);

  const toggle = (num: number) => {
    setExpandedIndex(expandedIndex === num ? null : num);
  };

  const getPreviousIteration = (iterationNumber: number): Iteration | null => {
    return iterations.find((it) => it.number === iterationNumber - 1) ?? null;
  };

  return (
    <div className="space-y-3">
      {sorted.map((iteration) => {
        const isExpanded = expandedIndex === iteration.number;
        const isBaseline = iteration.number === 1;
        const prev = getPreviousIteration(iteration.number);

        return (
          <div
            key={iteration.number}
            className="overflow-hidden rounded-lg border border-gray-200 bg-white"
          >
            {/* Collapsed row */}
            <button
              className="flex w-full items-center gap-4 px-4 py-3 text-left hover:bg-gray-50"
              onClick={() => toggle(iteration.number)}
            >
              {/* Circled iteration number */}
              <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border-2 border-blue-500 text-sm font-semibold text-blue-600">
                {iteration.number}
              </span>

              {/* Summary */}
              <div className="min-w-0 flex-1">
                <span className="text-sm font-medium text-gray-900">
                  {isBaseline ? 'Baseline' : iteration.summary}
                </span>
              </div>

              {/* Key metrics */}
              <div className="flex shrink-0 items-center gap-4 text-xs text-gray-500">
                <span>
                  R@5{' '}
                  <span className="font-medium text-blue-600">
                    {formatPercent(iteration.metrics.recallAt5)}
                  </span>
                </span>
                <span>
                  Halluc.{' '}
                  <span className="font-medium text-red-600">
                    {formatPercent(iteration.metrics.hallucinationRate)}
                  </span>
                </span>
                <span className="text-gray-400">{iteration.duration}</span>
              </div>

              {/* Expand arrow */}
              <svg
                className={`h-4 w-4 shrink-0 text-gray-400 transition-transform ${isExpanded ? 'rotate-180' : ''}`}
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={2}
              >
                <path strokeLinecap="round" strokeLinejoin="round" d="M19 9l-7 7-7-7" />
              </svg>
            </button>

            {/* Expanded content */}
            {isExpanded && (
              <div className="border-t border-gray-200 px-4 py-4 space-y-4">
                {/* Diagnosis */}
                {!isBaseline && iteration.diagnosis && (
                  <div>
                    <span className="inline-block rounded bg-yellow-100 px-2 py-0.5 text-xs font-medium text-yellow-800 mb-1">
                      Diagnosis
                    </span>
                    <p className="text-sm text-gray-700">{iteration.diagnosis}</p>
                  </div>
                )}

                {/* Config diff */}
                {!isBaseline && iteration.configDiff.length > 0 && (
                  <div>
                    <h4 className="text-xs font-medium text-gray-500 uppercase tracking-wide mb-1">
                      Config Changes
                    </h4>
                    <div className="rounded bg-gray-900 p-3 font-mono text-xs space-y-0.5">
                      {iteration.configDiff.map((change) => (
                        <div key={change.parameter}>
                          <div className="text-red-400">
                            - {change.parameter}: {change.oldValue}
                          </div>
                          <div className="text-green-400">
                            + {change.parameter}: {change.newValue}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {isBaseline && (
                  <p className="text-sm text-gray-500 italic">
                    Baseline iteration — no diagnosis or config changes.
                  </p>
                )}

                {/* Metric breakdown with before/after */}
                <div>
                  <h4 className="text-xs font-medium text-gray-500 uppercase tracking-wide mb-2">
                    Metrics
                  </h4>
                  <div className="grid grid-cols-2 gap-x-6 gap-y-1 text-sm sm:grid-cols-3">
                    {metricLabels.map(({ key, label }) => {
                      const current = iteration.metrics[key];
                      const previous = prev ? prev.metrics[key] : null;
                      return (
                        <div key={key} className="flex items-center justify-between py-1">
                          <span className="text-gray-600">{label}</span>
                          <span className="font-medium text-gray-900">
                            {previous !== null && (
                              <span className="text-gray-400 mr-1">
                                {formatPercent(previous)} →
                              </span>
                            )}
                            {formatPercent(current)}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
