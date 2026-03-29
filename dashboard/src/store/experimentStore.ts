import { create } from 'zustand';
import type { Experiment } from '../mockData';
import { mockExperiment, mockExperiments } from '../mockData';

const API_BASE = import.meta.env.VITE_API_URL as string | undefined;

interface ExperimentState {
  currentExperiment: Experiment | null;
  experiments: Experiment[];
  loading: boolean;
  error: string | null;
  fetchExperiment: (id: string) => Promise<void>;
  fetchExperiments: () => Promise<void>;
  startExperiment: (formData: FormData) => Promise<string | null>;
  stopExperiment: (id: string) => Promise<void>;
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  if (!API_BASE) {
    throw new Error('API unreachable');
  }
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    throw new Error(`API error: ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const useExperimentStore = create<ExperimentState>((set) => ({
  currentExperiment: null,
  experiments: [],
  loading: false,
  error: null,

  fetchExperiment: async (id: string) => {
    set({ loading: true, error: null });
    try {
      const data = await apiFetch<Experiment>(`/experiments/${id}`);
      set({ currentExperiment: data, loading: false });
    } catch {
      // Fall back to mock data if API is unreachable
      set({
        currentExperiment: mockExperiment,
        loading: false,
        error: 'Using mock data — API unreachable',
      });
    }
  },

  fetchExperiments: async () => {
    set({ loading: true, error: null });
    try {
      const data = await apiFetch<Experiment[]>('/experiments');
      set({ experiments: data, loading: false });
    } catch {
      // Fall back to mock data if API is unreachable
      set({
        experiments: mockExperiments,
        loading: false,
        error: 'Using mock data — API unreachable',
      });
    }
  },

  startExperiment: async (formData: FormData) => {
    set({ loading: true, error: null });
    try {
      const data = await apiFetch<{ id: string }>('/experiments', {
        method: 'POST',
        body: formData,
      });
      set({ loading: false });
      return data.id;
    } catch {
      set({ loading: false, error: 'Failed to start experiment' });
      return null;
    }
  },

  stopExperiment: async (id: string) => {
    set({ error: null });
    try {
      await apiFetch(`/experiments/${id}/stop`, { method: 'POST' });
      set((state) => ({
        currentExperiment: state.currentExperiment
          ? { ...state.currentExperiment, status: 'Stopped' as const }
          : null,
      }));
    } catch {
      set({ error: 'Failed to stop experiment' });
    }
  },
}));
