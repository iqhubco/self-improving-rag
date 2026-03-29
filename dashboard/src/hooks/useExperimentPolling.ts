import { useEffect, useRef } from 'react';
import { useExperimentStore } from '../store/experimentStore';

const POLL_INTERVAL = 5000;

export function useExperimentPolling(id: string | undefined) {
  const fetchExperiment = useExperimentStore((s) => s.fetchExperiment);
  const experiment = useExperimentStore((s) => s.currentExperiment);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    if (!id) return;

    // Fetch immediately
    void fetchExperiment(id);

    intervalRef.current = setInterval(() => {
      void fetchExperiment(id);
    }, POLL_INTERVAL);

    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
      }
    };
  }, [id, fetchExperiment]);

  // Stop polling when experiment is completed or stopped
  useEffect(() => {
    if (
      experiment &&
      (experiment.status === 'Complete' || experiment.status === 'Stopped') &&
      intervalRef.current
    ) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
  }, [experiment]);
}
