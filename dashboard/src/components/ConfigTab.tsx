import { useState } from 'react';
import type { Iteration } from '../mockData';

interface ConfigTabProps {
  iterations: Iteration[];
}

function getChangedKeys(
  current: Record<string, unknown>,
  previous: Record<string, unknown> | null,
): Set<string> {
  if (!previous) return new Set();
  const changed = new Set<string>();
  for (const key of Object.keys(current)) {
    if (JSON.stringify(current[key]) !== JSON.stringify(previous[key])) {
      changed.add(key);
    }
  }
  return changed;
}

function JsonPanel({
  title,
  config,
  changedKeys,
}: {
  title: string;
  config: Record<string, unknown>;
  changedKeys: Set<string>;
}) {
  return (
    <div className="flex-1 min-w-0">
      <h3 className="text-sm font-semibold text-gray-700 mb-2">{title}</h3>
      <div className="rounded-lg border border-gray-200 bg-gray-50 p-4 font-mono text-sm overflow-auto">
        <div className="text-gray-400">{'{'}</div>
        {Object.entries(config).map(([key, value], i, arr) => {
          const isChanged = changedKeys.has(key);
          return (
            <div
              key={key}
              className={`pl-4 ${isChanged ? 'bg-green-100 text-green-800 rounded' : 'text-gray-700'}`}
            >
              <span className="text-purple-600">"{key}"</span>
              <span className="text-gray-400">: </span>
              <span className={isChanged ? 'font-semibold' : ''}>
                {typeof value === 'string' ? (
                  <span className="text-green-700">"{value}"</span>
                ) : typeof value === 'boolean' ? (
                  <span className="text-blue-600">{String(value)}</span>
                ) : Array.isArray(value) ? (
                  <span className="text-orange-600">
                    [{value.map((v) => `"${v}"`).join(', ')}]
                  </span>
                ) : (
                  <span className="text-amber-700">{JSON.stringify(value)}</span>
                )}
              </span>
              {i < arr.length - 1 && <span className="text-gray-400">,</span>}
            </div>
          );
        })}
        <div className="text-gray-400">{'}'}</div>
      </div>
    </div>
  );
}

export default function ConfigTab({ iterations }: ConfigTabProps) {
  const sorted = [...iterations].sort((a, b) => b.number - a.number);
  const [selectedIteration, setSelectedIteration] = useState(sorted[0].number);

  const current = iterations.find((it) => it.number === selectedIteration)!;
  const previous = iterations.find((it) => it.number === selectedIteration - 1) ?? null;

  const indexChangedKeys = getChangedKeys(
    current.indexPipelineConfig,
    previous?.indexPipelineConfig ?? null,
  );
  const agentChangedKeys = getChangedKeys(
    current.agentConfig,
    previous?.agentConfig ?? null,
  );

  return (
    <div>
      <div className="mb-4 flex items-center gap-3">
        <label htmlFor="iteration-select" className="text-sm font-medium text-gray-700">
          Iteration:
        </label>
        <select
          id="iteration-select"
          value={selectedIteration}
          onChange={(e) => setSelectedIteration(Number(e.target.value))}
          className="rounded-md border border-gray-300 bg-white px-3 py-1.5 text-sm shadow-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
        >
          {sorted.map((it) => (
            <option key={it.number} value={it.number}>
              Iteration {it.number}{it.number === 1 ? ' (Baseline)' : ''}
            </option>
          ))}
        </select>
        {previous && (
          <span className="text-xs text-gray-500">
            Changes highlighted from Iteration {previous.number}
          </span>
        )}
      </div>

      <div className="flex gap-6">
        <JsonPanel
          title="Index Pipeline Config"
          config={current.indexPipelineConfig}
          changedKeys={indexChangedKeys}
        />
        <JsonPanel
          title="Agent Config"
          config={current.agentConfig}
          changedKeys={agentChangedKeys}
        />
      </div>
    </div>
  );
}
