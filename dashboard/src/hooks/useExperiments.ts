import { useEffect } from 'react';
import { useExperimentStore } from '../store/experimentStore';

export function useExperiments() {
  const fetchExperiments = useExperimentStore((s) => s.fetchExperiments);
  const experiments = useExperimentStore((s) => s.experiments);
  const loading = useExperimentStore((s) => s.loading);
  const error = useExperimentStore((s) => s.error);

  useEffect(() => {
    void fetchExperiments();
  }, [fetchExperiments]);

  return { experiments, loading, error };
}
