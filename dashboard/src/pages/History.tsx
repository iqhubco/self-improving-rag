import { useNavigate } from 'react-router-dom';
import type { ExperimentStatus } from '../mockData';
import { useExperiments } from '../hooks/useExperiments';

const statusColors: Record<ExperimentStatus, string> = {
  Indexing: 'bg-blue-100 text-blue-800',
  Evaluating: 'bg-yellow-100 text-yellow-800',
  Improving: 'bg-purple-100 text-purple-800',
  Complete: 'bg-green-100 text-green-800',
  Stopped: 'bg-gray-100 text-gray-800',
};

export default function History() {
  const navigate = useNavigate();
  const { experiments, loading, error } = useExperiments();

  if (loading && experiments.length === 0) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-gray-50">
        <p className="text-gray-500">Loading experiments...</p>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="mx-auto max-w-6xl px-6 py-8">
        <div className="flex items-center justify-between mb-6">
          <h1 className="text-2xl font-bold text-gray-900">
            Experiment History
          </h1>
          <button
            className="rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700"
            onClick={() => navigate('/')}
          >
            New Experiment
          </button>
        </div>

        {error && (
          <div className="mb-4 rounded-md bg-yellow-50 border border-yellow-200 px-4 py-2 text-sm text-yellow-800">
            {error}
          </div>
        )}

        <div className="overflow-hidden rounded-lg border border-gray-200 bg-white">
          <table className="min-w-full divide-y divide-gray-200">
            <thead className="bg-gray-50">
              <tr>
                <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                  Name
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                  Domain
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                  Iterations
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                  Recall@5
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                  Hallucination
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                  Faithfulness
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                  Status
                </th>
                <th className="px-4 py-3 text-left text-xs font-medium uppercase text-gray-500">
                  Date
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-200">
              {experiments.map((exp) => {
                const finalMetrics =
                  exp.iterations[exp.iterations.length - 1]?.metrics;

                return (
                  <tr
                    key={exp.id}
                    className="cursor-pointer hover:bg-gray-50 transition-colors"
                    onClick={() => navigate(`/experiment/${exp.id}`)}
                  >
                    <td className="whitespace-nowrap px-4 py-3 text-sm font-medium text-gray-900">
                      {exp.name}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-sm text-gray-500 capitalize">
                      {exp.domain}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-sm text-gray-500">
                      {exp.currentIteration}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-sm text-gray-900">
                      {finalMetrics
                        ? `${(finalMetrics.recallAt5 * 100).toFixed(0)}%`
                        : '—'}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-sm text-gray-900">
                      {finalMetrics
                        ? `${(finalMetrics.hallucinationRate * 100).toFixed(0)}%`
                        : '—'}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-sm text-gray-900">
                      {finalMetrics
                        ? `${(finalMetrics.faithfulness * 100).toFixed(0)}%`
                        : '—'}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <span
                        className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${statusColors[exp.status]}`}
                      >
                        {exp.status}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-sm text-gray-500">
                      {new Date(exp.createdAt).toLocaleDateString()}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
