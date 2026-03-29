import { useState } from 'react';
import { useParams } from 'react-router-dom';
import type { ExperimentStatus } from '../mockData';
import MetricsTab from '../components/MetricsTab';
import IterationsTab from '../components/IterationsTab';
import ConfigTab from '../components/ConfigTab';
import { useExperimentStore } from '../store/experimentStore';
import { useExperimentPolling } from '../hooks/useExperimentPolling';

const statusColors: Record<ExperimentStatus, string> = {
  Indexing: 'bg-blue-100 text-blue-800',
  Evaluating: 'bg-yellow-100 text-yellow-800',
  Improving: 'bg-purple-100 text-purple-800',
  Complete: 'bg-green-100 text-green-800',
  Stopped: 'bg-gray-100 text-gray-800',
};

type Tab = 'Metrics' | 'Iterations' | 'Config';

export default function ExperimentDashboard() {
  const { id } = useParams<{ id: string }>();
  const [activeTab, setActiveTab] = useState<Tab>('Metrics');

  useExperimentPolling(id);
  const experiment = useExperimentStore((s) => s.currentExperiment);
  const loading = useExperimentStore((s) => s.loading);
  const error = useExperimentStore((s) => s.error);
  const stopExperiment = useExperimentStore((s) => s.stopExperiment);

  const tabs: Tab[] = ['Metrics', 'Iterations', 'Config'];

  if (loading && !experiment) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-gray-50">
        <p className="text-gray-500">Loading experiment...</p>
      </div>
    );
  }

  if (!experiment) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-gray-50">
        <div className="text-center">
          {error ? (
            <div className="rounded-md bg-red-50 border border-red-200 px-6 py-4">
              <p className="text-sm text-red-800">{error}</p>
            </div>
          ) : (
            <p className="text-gray-500">Experiment not found.</p>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Status Bar */}
      <div className="bg-white border-b border-gray-200 px-6 py-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-4">
            <h1 className="text-xl font-semibold text-gray-900">
              {experiment.name}
            </h1>
            <span className="text-sm text-gray-500">
              Iteration {experiment.currentIteration}
            </span>
            <span
              className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${statusColors[experiment.status]}`}
            >
              {experiment.status}
            </span>
          </div>
          <button
            className="rounded-md bg-red-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-red-700 disabled:opacity-50"
            disabled={
              experiment.status === 'Complete' ||
              experiment.status === 'Stopped'
            }
            onClick={() => id && void stopExperiment(id)}
          >
            Stop
          </button>
        </div>
      </div>

      {/* Tabs */}
      <div className="border-b border-gray-200 bg-white px-6">
        <nav className="-mb-px flex gap-6">
          {tabs.map((tab) => (
            <button
              key={tab}
              className={`border-b-2 py-3 text-sm font-medium ${
                activeTab === tab
                  ? 'border-blue-500 text-blue-600'
                  : 'border-transparent text-gray-500 hover:border-gray-300 hover:text-gray-700'
              }`}
              onClick={() => setActiveTab(tab)}
            >
              {tab}
            </button>
          ))}
        </nav>
      </div>

      {/* Tab Content */}
      <div className="p-6">
        {activeTab === 'Metrics' && (
          <MetricsTab iterations={experiment.iterations} />
        )}
        {activeTab === 'Iterations' && (
          <IterationsTab iterations={experiment.iterations} />
        )}
        {activeTab === 'Config' && (
          <ConfigTab iterations={experiment.iterations} />
        )}
      </div>
    </div>
  );
}
