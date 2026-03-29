export type ExperimentStatus =
  | 'Indexing'
  | 'Evaluating'
  | 'Improving'
  | 'Complete'
  | 'Stopped';

export interface Metrics {
  hallucinationRate: number;
  faithfulness: number;
  recallAt1: number;
  recallAt5: number;
  answerRelevance: number;
  contextRelevance: number;
}

export interface ConfigChange {
  parameter: string;
  oldValue: string;
  newValue: string;
}

export interface Iteration {
  number: number;
  summary: string;
  diagnosis: string | null;
  configDiff: ConfigChange[];
  metrics: Metrics;
  duration: string;
  indexPipelineConfig: Record<string, unknown>;
  agentConfig: Record<string, unknown>;
}

export interface Experiment {
  id: string;
  name: string;
  domain: string;
  status: ExperimentStatus;
  currentIteration: number;
  iterations: Iteration[];
  createdAt: string;
  completedAt: string | null;
}

export const mockExperiment: Experiment = {
  id: 'exp-001',
  name: 'victorian-bench-book',
  domain: 'legal',
  status: 'Evaluating',
  currentIteration: 4,
  createdAt: '2026-03-28T10:00:00Z',
  completedAt: null,
  iterations: [
    {
      number: 1,
      summary: 'Baseline run with default configuration',
      diagnosis: null,
      configDiff: [],
      metrics: {
        hallucinationRate: 0.35,
        faithfulness: 0.62,
        recallAt1: 0.28,
        recallAt5: 0.52,
        answerRelevance: 0.58,
        contextRelevance: 0.45,
      },
      duration: '3m 12s',
      indexPipelineConfig: {
        chunk_size: 512,
        chunk_overlap: 64,
        split_strategy: 'recursive',
        add_title_prefix: true,
        add_summary: false,
        add_keywords: false,
        embedding_model: 'text-embedding-3-small',
        embed_fields: ['text'],
        similarity_metric: 'cosine',
      },
      agentConfig: {
        query_rewrite: false,
        query_decompose: false,
        hyde: false,
        retrieval_k: 5,
        search_type: 'hybrid',
        hybrid_alpha: 0.5,
        use_reranker: false,
        llm_model: 'gpt-4o-mini',
        temperature: 0.1,
        system_prompt: 'default',
        max_context_tokens: 4000,
        citation_mode: true,
        self_check: false,
      },
    },
    {
      number: 2,
      summary: 'Enabled title prefix and increased chunk size',
      diagnosis:
        'Retrieval miss: chunks too small, losing context around legal definitions. Title prefix missing makes it harder to match section-specific queries.',
      configDiff: [
        {
          parameter: 'chunk_size',
          oldValue: '512',
          newValue: '768',
        },
        {
          parameter: 'add_title_prefix',
          oldValue: 'true',
          newValue: 'true',
        },
        {
          parameter: 'retrieval_k',
          oldValue: '5',
          newValue: '8',
        },
      ],
      metrics: {
        hallucinationRate: 0.3,
        faithfulness: 0.68,
        recallAt1: 0.35,
        recallAt5: 0.61,
        answerRelevance: 0.63,
        contextRelevance: 0.52,
      },
      duration: '4m 05s',
      indexPipelineConfig: {
        chunk_size: 768,
        chunk_overlap: 64,
        split_strategy: 'recursive',
        add_title_prefix: true,
        add_summary: false,
        add_keywords: false,
        embedding_model: 'text-embedding-3-small',
        embed_fields: ['text'],
        similarity_metric: 'cosine',
      },
      agentConfig: {
        query_rewrite: false,
        query_decompose: false,
        hyde: false,
        retrieval_k: 8,
        search_type: 'hybrid',
        hybrid_alpha: 0.5,
        use_reranker: false,
        llm_model: 'gpt-4o-mini',
        temperature: 0.1,
        system_prompt: 'default',
        max_context_tokens: 4000,
        citation_mode: true,
        self_check: false,
      },
    },
    {
      number: 3,
      summary: 'Switched to large embedding model and enabled reranker',
      diagnosis:
        'Ranking miss: relevant documents retrieved but not in top positions. Embedding model lacks sufficient dimensionality for legal terminology.',
      configDiff: [
        {
          parameter: 'embedding_model',
          oldValue: 'text-embedding-3-small',
          newValue: 'text-embedding-3-large',
        },
        {
          parameter: 'use_reranker',
          oldValue: 'false',
          newValue: 'true',
        },
      ],
      metrics: {
        hallucinationRate: 0.22,
        faithfulness: 0.75,
        recallAt1: 0.48,
        recallAt5: 0.72,
        answerRelevance: 0.71,
        contextRelevance: 0.64,
      },
      duration: '5m 38s',
      indexPipelineConfig: {
        chunk_size: 768,
        chunk_overlap: 64,
        split_strategy: 'recursive',
        add_title_prefix: true,
        add_summary: false,
        add_keywords: false,
        embedding_model: 'text-embedding-3-large',
        embed_fields: ['text'],
        similarity_metric: 'cosine',
      },
      agentConfig: {
        query_rewrite: false,
        query_decompose: false,
        hyde: false,
        retrieval_k: 8,
        search_type: 'hybrid',
        hybrid_alpha: 0.5,
        use_reranker: true,
        llm_model: 'gpt-4o-mini',
        temperature: 0.1,
        system_prompt: 'default',
        max_context_tokens: 4000,
        citation_mode: true,
        self_check: false,
      },
    },
    {
      number: 4,
      summary: 'Enabled query rewrite and switched to legal specialist prompt',
      diagnosis:
        'Query mismatch: user queries use colloquial language that does not match legal terminology in the corpus. Generation could benefit from domain-specific prompting.',
      configDiff: [
        {
          parameter: 'query_rewrite',
          oldValue: 'false',
          newValue: 'true',
        },
        {
          parameter: 'system_prompt',
          oldValue: 'default',
          newValue: 'legal_specialist',
        },
      ],
      metrics: {
        hallucinationRate: 0.15,
        faithfulness: 0.82,
        recallAt1: 0.55,
        recallAt5: 0.78,
        answerRelevance: 0.79,
        contextRelevance: 0.71,
      },
      duration: '6m 21s',
      indexPipelineConfig: {
        chunk_size: 768,
        chunk_overlap: 64,
        split_strategy: 'recursive',
        add_title_prefix: true,
        add_summary: false,
        add_keywords: false,
        embedding_model: 'text-embedding-3-large',
        embed_fields: ['text'],
        similarity_metric: 'cosine',
      },
      agentConfig: {
        query_rewrite: true,
        query_decompose: false,
        hyde: false,
        retrieval_k: 8,
        search_type: 'hybrid',
        hybrid_alpha: 0.5,
        use_reranker: true,
        llm_model: 'gpt-4o-mini',
        temperature: 0.1,
        system_prompt: 'legal_specialist',
        max_context_tokens: 4000,
        citation_mode: true,
        self_check: false,
      },
    },
  ],
};

export const mockExperiments: Experiment[] = [
  { ...mockExperiment, status: 'Complete', completedAt: '2026-03-28T14:30:00Z' },
  {
    id: 'exp-002',
    name: 'medical-guidelines',
    domain: 'medical',
    status: 'Complete',
    currentIteration: 6,
    createdAt: '2026-03-26T09:00:00Z',
    completedAt: '2026-03-26T15:45:00Z',
    iterations: [
      {
        number: 1,
        summary: 'Baseline',
        diagnosis: null,
        configDiff: [],
        metrics: {
          hallucinationRate: 0.4,
          faithfulness: 0.55,
          recallAt1: 0.2,
          recallAt5: 0.45,
          answerRelevance: 0.5,
          contextRelevance: 0.4,
        },
        duration: '2m 50s',
        indexPipelineConfig: {},
        agentConfig: {},
      },
    ],
  },
  {
    id: 'exp-003',
    name: 'technical-docs-api',
    domain: 'technical docs',
    status: 'Stopped',
    currentIteration: 3,
    createdAt: '2026-03-27T11:00:00Z',
    completedAt: null,
    iterations: [
      {
        number: 1,
        summary: 'Baseline',
        diagnosis: null,
        configDiff: [],
        metrics: {
          hallucinationRate: 0.28,
          faithfulness: 0.7,
          recallAt1: 0.32,
          recallAt5: 0.58,
          answerRelevance: 0.65,
          contextRelevance: 0.55,
        },
        duration: '3m 05s',
        indexPipelineConfig: {},
        agentConfig: {},
      },
    ],
  },
];
