import axios from 'axios';

export interface PredictionRequest {
  company: string;
  type_name: string;
  ram_gb: number;
  storage_gb: number;
  screen_inches: number;
  weight_kg: number;
  os: string;
  cpu_brand: string;
  gpu_brand: string;
  cpu_family?: string;
  gpu_family?: string;
  resolution: string;
  has_ssd: boolean;
  touchscreen: boolean;
  ips_panel: boolean;
}

export interface PredictionResponse {
  predicted_price: number;
  model_used: string;
  test_r2: number;
  test_mae: number;
}

export interface CompareResponse {
  before_predictions: Record<string, number>;
  predictions: Record<string, number>;
  best_model: string;
}

export interface ModelMetrics {
  name: string;
  mae_gap: number;
  train_mae: number;
  cv_mae: number;
  cv_mae_sd: number;
  cv_rmse: number;
  cv_r2: number;
}

export interface MetricsData {
  raw_samples: number;
  seed: number;
  research: {
    repeats: number;
    importance: { label: string; mean: number; sd: number }[];
    median_error: number;
    test_points: [number, number][];
  };
  before: Record<string, ModelMetrics>;
  before_best: string;
  before_test: { mae: number; rmse: number; r2: number };
  tuning: {
    inner_folds: number;
    tolerance: number;
    history: Record<string, { final_search: { choice: Record<string, number | null> } }>;
  };
  models: Record<string, ModelMetrics>;
  best_model: string;
  training_samples: number;
  test_samples: number;
  clean_samples: number;
  folds: number;
  test: { mae: number; rmse: number; r2: number };
}

// Vite embeds the last training report so research is available without a running API.
declare const __REPORT__: MetricsData;
export const savedMetrics = __REPORT__;

export interface OptionsData {
  companies: string[];
  type_names: string[];
  operating_systems: string[];
  cpu_families: string[];
  gpu_families: string[];
  resolutions: string[];
  ram_options: number[];
  storage_options: number[];
}

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || 'http://127.0.0.1:8001',
  timeout: 10000,
});

export const getMetrics = async (): Promise<MetricsData> => (await api.get('/metrics')).data;
export const getOptions = async (): Promise<OptionsData> => (await api.get('/options')).data;
export const predict = async (data: PredictionRequest): Promise<PredictionResponse> =>
  (await api.post('/predict', data)).data;
export const compare = async (data: PredictionRequest): Promise<CompareResponse> =>
  (await api.post('/compare', data)).data;
