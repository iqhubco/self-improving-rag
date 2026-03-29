import { useState, useCallback, type DragEvent, type ChangeEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { useExperimentStore } from '../store/experimentStore';

interface FormState {
  experimentName: string;
  domainHint: string;
  corpusFiles: File[];
  qaFile: File | null;
  qaRowCount: number | null;
  maxIterations: number;
}

function parseCSVRowCount(file: File): Promise<number> {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = (e) => {
      const text = e.target?.result as string;
      // Count non-empty lines minus header
      const lines = text.split('\n').filter((line) => line.trim().length > 0);
      resolve(Math.max(0, lines.length - 1));
    };
    reader.readAsText(file);
  });
}

function toKebabCase(value: string): string {
  return value
    .toLowerCase()
    .replace(/\s+/g, '-')
    .replace(/[^a-z0-9-]/g, '');
}

const ACCEPTED_CORPUS_TYPES = '.csv,.pdf';
const ACCEPTED_QA_TYPES = '.csv';

const DOMAIN_OPTIONS = [
  { value: '', label: 'Select domain...' },
  { value: 'legal', label: 'Legal' },
  { value: 'medical', label: 'Medical' },
  { value: 'technical-docs', label: 'Technical Docs' },
  { value: 'general', label: 'General' },
];

export default function Upload() {
  const navigate = useNavigate();
  const startExperiment = useExperimentStore((s) => s.startExperiment);
  const storeLoading = useExperimentStore((s) => s.loading);
  const storeError = useExperimentStore((s) => s.error);

  const [form, setForm] = useState<FormState>({
    experimentName: '',
    domainHint: '',
    corpusFiles: [],
    qaFile: null,
    qaRowCount: null,
    maxIterations: 10,
  });

  const [corpusDragActive, setCorpusDragActive] = useState(false);
  const [qaDragActive, setQaDragActive] = useState(false);

  const isValid =
    form.experimentName.trim().length > 0 &&
    form.corpusFiles.length > 0 &&
    form.qaFile !== null;

  const handleNameChange = (e: ChangeEvent<HTMLInputElement>) => {
    setForm((prev) => ({
      ...prev,
      experimentName: toKebabCase(e.target.value),
    }));
  };

  const handleCorpusFiles = useCallback((files: FileList | null) => {
    if (!files) return;
    const accepted = Array.from(files).filter(
      (f) => f.name.endsWith('.csv') || f.name.endsWith('.pdf'),
    );
    if (accepted.length > 0) {
      setForm((prev) => ({
        ...prev,
        corpusFiles: [...prev.corpusFiles, ...accepted],
      }));
    }
  }, []);

  const handleQAFile = useCallback(async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    if (!file.name.endsWith('.csv')) return;
    const rowCount = await parseCSVRowCount(file);
    setForm((prev) => ({ ...prev, qaFile: file, qaRowCount: rowCount }));
  }, []);

  const handleCorpusDrop = useCallback(
    (e: DragEvent) => {
      e.preventDefault();
      setCorpusDragActive(false);
      handleCorpusFiles(e.dataTransfer.files);
    },
    [handleCorpusFiles],
  );

  const handleQADrop = useCallback(
    (e: DragEvent) => {
      e.preventDefault();
      setQaDragActive(false);
      void handleQAFile(e.dataTransfer.files);
    },
    [handleQAFile],
  );

  const preventDefaults = (e: DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const removeCorpusFile = (index: number) => {
    setForm((prev) => ({
      ...prev,
      corpusFiles: prev.corpusFiles.filter((_, i) => i !== index),
    }));
  };

  const removeQAFile = () => {
    setForm((prev) => ({ ...prev, qaFile: null, qaRowCount: null }));
  };

  const handleSubmit = async () => {
    if (!form.qaFile) return;
    const formData = new FormData();
    formData.append('name', form.experimentName);
    formData.append('domain_hint', form.domainHint || 'general');
    formData.append('max_iterations', String(form.maxIterations));
    for (const file of form.corpusFiles) {
      formData.append('corpus_files', file);
    }
    formData.append('qa_pairs_file', form.qaFile);

    const experimentId = await startExperiment(formData);
    if (experimentId) {
      navigate(`/experiment/${experimentId}`);
    }
  };

  return (
    <div className="mx-auto max-w-3xl p-8">
      <h1 className="text-2xl font-bold text-gray-900">New Experiment</h1>
      <p className="mt-1 text-sm text-gray-500">
        Configure and start a new self-improving RAG experiment.
      </p>

      <div className="mt-8 space-y-8">
        {/* Experiment Name */}
        <div>
          <label
            htmlFor="experiment-name"
            className="block text-sm font-medium text-gray-700"
          >
            Experiment Name
          </label>
          <input
            id="experiment-name"
            type="text"
            value={form.experimentName}
            onChange={handleNameChange}
            placeholder="my-experiment"
            className="mt-1 block w-full rounded-md border border-gray-300 px-3 py-2 text-sm shadow-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500 focus:outline-none"
          />
          <p className="mt-1 text-xs text-gray-400">
            Kebab-case only (e.g. my-experiment)
          </p>
        </div>

        {/* Domain Hint */}
        <div>
          <label
            htmlFor="domain-hint"
            className="block text-sm font-medium text-gray-700"
          >
            Domain Hint
          </label>
          <select
            id="domain-hint"
            value={form.domainHint}
            onChange={(e) =>
              setForm((prev) => ({ ...prev, domainHint: e.target.value }))
            }
            className="mt-1 block w-full rounded-md border border-gray-300 px-3 py-2 text-sm shadow-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500 focus:outline-none"
          >
            {DOMAIN_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>

        {/* Corpus Files Upload */}
        <div>
          <label className="block text-sm font-medium text-gray-700">
            Corpus Files
          </label>
          <div
            onDrop={handleCorpusDrop}
            onDragOver={(e) => {
              preventDefaults(e);
              setCorpusDragActive(true);
            }}
            onDragLeave={() => setCorpusDragActive(false)}
            className={`mt-1 flex flex-col items-center justify-center rounded-lg border-2 border-dashed p-8 transition-colors ${
              corpusDragActive
                ? 'border-blue-400 bg-blue-50'
                : 'border-gray-300 bg-gray-50'
            }`}
          >
            <p className="text-sm text-gray-500">
              Drag & drop CSV or PDF files here, or{' '}
              <label className="cursor-pointer font-medium text-blue-600 hover:text-blue-500">
                browse
                <input
                  type="file"
                  multiple
                  accept={ACCEPTED_CORPUS_TYPES}
                  onChange={(e) => handleCorpusFiles(e.target.files)}
                  className="hidden"
                />
              </label>
            </p>
            <p className="mt-1 text-xs text-gray-400">
              Accepts CSV and PDF files
            </p>
          </div>
          {form.corpusFiles.length > 0 && (
            <ul className="mt-2 space-y-1">
              {form.corpusFiles.map((file, i) => (
                <li
                  key={`${file.name}-${i}`}
                  className="flex items-center justify-between rounded bg-gray-50 px-3 py-1.5 text-sm"
                >
                  <span className="text-gray-700">{file.name}</span>
                  <button
                    onClick={() => removeCorpusFile(i)}
                    className="text-gray-400 hover:text-red-500"
                  >
                    ×
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        {/* Q&A Pairs Upload */}
        <div>
          <label className="block text-sm font-medium text-gray-700">
            Q&A Pairs
          </label>
          <div
            onDrop={handleQADrop}
            onDragOver={(e) => {
              preventDefaults(e);
              setQaDragActive(true);
            }}
            onDragLeave={() => setQaDragActive(false)}
            className={`mt-1 flex flex-col items-center justify-center rounded-lg border-2 border-dashed p-8 transition-colors ${
              qaDragActive
                ? 'border-blue-400 bg-blue-50'
                : 'border-gray-300 bg-gray-50'
            }`}
          >
            {form.qaFile ? (
              <div className="text-center">
                <p className="text-sm font-medium text-gray-700">
                  {form.qaFile.name}
                </p>
                <p className="mt-1 text-xs text-gray-500">
                  {form.qaRowCount} Q&A pairs
                </p>
                <button
                  onClick={removeQAFile}
                  className="mt-2 text-xs text-red-500 hover:text-red-700"
                >
                  Remove
                </button>
              </div>
            ) : (
              <>
                <p className="text-sm text-gray-500">
                  Drag & drop Q&A CSV file here, or{' '}
                  <label className="cursor-pointer font-medium text-blue-600 hover:text-blue-500">
                    browse
                    <input
                      type="file"
                      accept={ACCEPTED_QA_TYPES}
                      onChange={(e) => void handleQAFile(e.target.files)}
                      className="hidden"
                    />
                  </label>
                </p>
                <p className="mt-1 text-xs text-gray-400">CSV only</p>
              </>
            )}
          </div>
        </div>

        {/* Settings */}
        <div>
          <label
            htmlFor="max-iterations"
            className="block text-sm font-medium text-gray-700"
          >
            Max Iterations
          </label>
          <input
            id="max-iterations"
            type="number"
            min={1}
            max={100}
            value={form.maxIterations}
            onChange={(e) =>
              setForm((prev) => ({
                ...prev,
                maxIterations: parseInt(e.target.value, 10) || 1,
              }))
            }
            className="mt-1 block w-32 rounded-md border border-gray-300 px-3 py-2 text-sm shadow-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500 focus:outline-none"
          />
        </div>

        {/* Error */}
        {storeError && (
          <div className="rounded-md bg-red-50 border border-red-200 px-4 py-2 text-sm text-red-800">
            {storeError}
          </div>
        )}

        {/* Submit */}
        <button
          onClick={() => void handleSubmit()}
          disabled={!isValid || storeLoading}
          className="rounded-md bg-blue-600 px-6 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-blue-700 focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 focus:outline-none disabled:cursor-not-allowed disabled:bg-gray-300"
        >
          {storeLoading ? 'Starting...' : 'Start Experiment'}
        </button>
      </div>
    </div>
  );
}
