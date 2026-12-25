import { useState, useEffect, useRef } from 'react';
import Research from './Research';
import Laptop from './Laptop';
import { savedMetrics } from './api';
import './research.css';

import {
  getMetrics,
  getOptions,
  predict,
  compare,
} from './api';
import type {
  PredictionRequest,
  PredictionResponse,
  CompareResponse,
  MetricsData,
  OptionsData
} from './api';

const money = (value: number) => '€' + value.toLocaleString('en-IE', {
  minimumFractionDigits: 2, maximumFractionDigits: 2,
});

function App() {
  const [metrics, setMetrics] = useState<MetricsData>(savedMetrics);
  const log = useRef<HTMLDivElement>(null);
  const [attempt, retry] = useState(0);
  const [options, setOptions] = useState<OptionsData | null>(null);
  const [loading, setLoading] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [comparison, setComparison] = useState<CompareResponse | null>(null);

  // Form state
  const [error, setError] = useState('');
  const [formData, updateForm] = useState<PredictionRequest>({
    company: 'Dell',
    type_name: 'Notebook',
    ram_gb: 8,
    storage_gb: 512,
    screen_inches: 15.6,
    weight_kg: 2.0,
    os: 'Windows 10',
    cpu_brand: 'Intel',
    cpu_family: 'Intel Core i5',
    gpu_family: 'Intel HD',
    resolution: '1920x1080',
    gpu_brand: 'Intel',
    has_ssd: true,
    touchscreen: false,
    ips_panel: false
  });

  // Chat state
  const [chatMessages, setChatMessages] = useState<Array<{text: string, isBot: boolean, time: string}>>([
    {
      text: "Ask about the model results, the most important specifications, or a historical price estimate. For a price, I use your form settings for any details you leave out.",
      isBot: true,
      time: new Date().toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})
    }
  ]);
  const [chatInput, setChatInput] = useState('');

  useEffect(() => {
    let active = true;
    Promise.all([getMetrics(), getOptions()]).then(([results, choices]) => {
      if (!active || !results.research) return;
      setMetrics(results);
      setOptions(choices);
    }).catch(() => {
      if (active) setOptions(null);
    }).finally(() => {
      if (active) setLoading(false);
    });
    return () => { active = false };
  }, [attempt]);

  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [chatMessages]);

  useEffect(() => {
    if (prediction || comparison || error) {
      document.getElementById('estimate-output')?.scrollIntoView({block:'nearest'});
    }
  }, [prediction, comparison, error]);

  const setFormData = (data: PredictionRequest) => {
    updateForm(data);
    setPrediction(null);
    setComparison(null);
    setError('');
  };

  const submit = async (all: boolean) => {
    setFormData(formData);
    if (!(formData.screen_inches >= 10.1 && formData.screen_inches <= 18.4 &&
          formData.weight_kg >= 0.69 && formData.weight_kg <= 4.7)) {
      setError('Use a screen between 10.1 and 18.4 inches and a weight between 0.69 and 4.7 kg.');
      return;
    }
    setPredicting(true);
    try {
      if (all) setComparison(await compare(formData));
      else setPrediction(await predict(formData));
    } catch {
      setError('Could not calculate a price. Check the specifications and the API connection.');
    } finally {
      setPredicting(false);
    }
  };

  const ranked = Object.entries(metrics?.models ?? {}).sort((a,b) => a[1].cv_mae - b[1].cv_mae);
  const selected = metrics?.models[metrics.best_model];

  // Smart chat response handler
  const handleChatSend = async (input = chatInput) => {
    if (!input.trim() || chatMessages.some(m => m.text === 'Thinking...')) return;
    
    const userMessage = {
      text: input,
      isBot: false,
      time: new Date().toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})
    };
    
    setChatMessages(prev => [...prev, userMessage]);
    const query = input.toLowerCase();
    setChatInput('');
    
    // Add typing indicator
    setChatMessages(prev => [...prev, {
      text: "Thinking...",
      isBot: true,
      time: new Date().toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})
    }]);
    
    let response = '';
    
    // Smart response logic
    if (/important|importance|influence/.test(query)) {
      response = 'The largest increases in error after shuffling were\n' +
        metrics.research.importance.slice(0, 3).map(r => r.label + '  ' + money(r.mean)).join('\n');
    } else if (/overfit|tuning/.test(query)) {
      response = `The Random Forest gap fell from ${money(metrics.before.random_forest.mae_gap)} to ${money(metrics.models.random_forest.mae_gap)}. Validation error rose slightly. Switching to Gradient Boosting accounts for most of the improvement in the gap.`;
    } else if (/accuracy|accurate|test error/.test(query)) {
      response = `On ${metrics.test_samples} historical test laptops, the average absolute error was ${money(metrics.test.mae)} and the median was ${money(metrics.research.median_error)}. R² was ${metrics.test.r2.toFixed(3)}.`;
    } else if (!options && /price|cost|how much|envy/.test(query)) {
      response = 'The prediction server is offline. The saved results and research questions are still available.';
    } else if (query.includes('best') && (query.includes('model') || query.includes('prediction'))) {
      response = `${selected?.name} was selected using ${metrics?.folds}-fold cross-validation. Its validation MAE was ${money(selected!.cv_mae)} and its final test MAE was ${money(metrics!.test.mae)}. The model was fitted on ${metrics?.training_samples} listings.`;
    }
    else if (query.includes('hp') && query.includes('envy')) {
      // Parse RAM from query - MUST have 'gb' or 'ram' to avoid matching model numbers like '2-in-1'
      // Match patterns: "16gb", "16 gb", "16gb ram", "ram 16gb", "ram: 16"
      const ramMatch = query.match(/(\d+)\s*gb\s*ram|ram[:\s]*(\d+)/i) || query.match(/\b(2|4|6|8|12|16|24|32|64)\s*gb(?!\s*(?:storage|ssd|hdd))/i);
      const parsedRam = ramMatch ? parseInt(ramMatch[1] || ramMatch[2]) : 8;
      
      // Parse screen size (e.g., "14 inch", "15.6 inches", "14"") - must have inch/inches/"
      const screenMatch = query.match(/(\d+(?:\.\d+)?)\s*(?:inch|inches|")/i);
      const parsedScreen = screenMatch ? parseFloat(screenMatch[1]) : 13.3;
      
      // Parse storage - must have storage/ssd/hdd or be followed by tb/gb with storage context
      const storageMatch = query.match(/(\d+)\s*(?:gb|tb)\s*(?:storage|ssd|hdd)/i) || 
                          query.match(/(?:storage|ssd|hdd)[:\s]*(\d+)\s*(?:gb|tb)?/i);
      let parsedStorage = 256;
      if (storageMatch) {
        parsedStorage = parseInt(storageMatch[1]);
        if (query.includes('tb') && parsedStorage < 10) parsedStorage *= 1024;
      }
      
      // Parse weight (e.g., "1.5 kg", "2kg")
      const weightMatch = query.match(/(\d+(?:\.\d+)?)\s*(?:kg|kilogram)/i);
      const parsedWeight = weightMatch ? parseFloat(weightMatch[1]) : (parsedScreen > 14 ? 2.0 : 1.5);
      
      // Check for GPU mentions
      const hasNvidia = query.includes('nvidia') || query.includes('geforce') || query.includes('rtx') || query.includes('gtx');
      const hasAmd = query.includes('amd') || query.includes('radeon');
      const gpuBrand = hasNvidia ? 'Nvidia' : hasAmd ? 'AMD' : 'Intel';
      
      // Check for touchscreen/ips mentions
      const hasTouchscreen = !query.includes('no touch') && !query.includes('non-touch');
      const hasIps = !query.includes('no ips');
      
      const hpEnvyData = {
        ...formData,
        gpu_family: undefined,
        company: 'HP',
        type_name: '2 in 1 Convertible',
        ram_gb: parsedRam,
        storage_gb: parsedStorage,
        screen_inches: parsedScreen,
        weight_kg: parsedWeight,
        gpu_brand: gpuBrand,
        has_ssd: true,
        touchscreen: hasTouchscreen,
        ips_panel: hasIps
      };
      
      try {
        const result = await predict(hpEnvyData);
        const specs = [
          `${parsedRam}GB RAM`,
          `${parsedStorage}GB SSD`,
          `${parsedScreen}" screen`,
          gpuBrand !== 'Intel' ? `${gpuBrand} GPU` : null
        ].filter(Boolean).join(', ');
        
        response = `Based on HP Envy 2-in-1 Convertible specs (${specs}), the predicted price is approximately €${result.predicted_price.toLocaleString()}. This historical estimate uses ${result.model_used}. Its test MAE was ${money(result.test_mae)}.`;
      } catch {
        response = 'I could not estimate this configuration. Check the specifications in the form and try again.';
      }
    }
    else if (query.includes('compare') || query.includes('difference')) {
      response = 'Average absolute error across validation folds, lowest first\n' +
        ranked.map(([,m]) => m.name + '  ' + money(m.cv_mae)).join('\n');
    }
    else if (query.includes('price') || query.includes('cost') || query.includes('how much')) {
      // General price query - parse all specs from query
      
      // Detect brand
      const brand = options?.companies.find(b => query.split(/\W+/).includes(b.toLowerCase()))
        ?? (query.includes('macbook') ? 'Apple' : formData.company);

      // Detect laptop type - check specific models FIRST
      let laptopType = formData.type_name;
      
      // Specific product lines override generic type
      if (query.includes('macbook pro') || query.includes('macbook air')) {
        laptopType = 'Ultrabook';
      } else if (query.includes('legion') || query.includes('rog') || query.includes('predator') || 
                 query.includes('omen') || query.includes('alienware') || query.includes('nitro')) {
        laptopType = 'Gaming';
      } else if (query.includes('thinkpad') || query.includes('latitude') || query.includes('probook')) {
        laptopType = 'Notebook';
      } else if (query.includes('surface') || query.includes('yoga') || query.includes('spectre') || 
                 query.includes('envy x360') || query.includes('flip')) {
        laptopType = '2 in 1 Convertible';
      } else if (query.includes('precision') || query.includes('zbook') || query.includes('thinkpad p')) {
        laptopType = 'Workstation';
      } else {
        // Fall back to generic type keywords
        const types: Record<string, string> = { 
          'gaming': 'Gaming', 
          'ultrabook': 'Ultrabook', 
          'notebook': 'Notebook', 
          'workstation': 'Workstation', 
          '2 in 1': '2 in 1 Convertible', 
          'convertible': '2 in 1 Convertible' 
        };
        for (const [key, value] of Object.entries(types)) {
          if (query.includes(key)) { laptopType = value; break; }
        }
        // Brand-based defaults if no type detected
        if (laptopType === formData.type_name) {
          if (brand === 'Apple') laptopType = 'Ultrabook';
          else if (brand === 'MSI') laptopType = 'Gaming';
        }
      }
      
      // Parse RAM - MUST have 'gb' or 'ram' keyword to avoid matching model numbers
      const ramMatch = query.match(/(\d+)\s*gb\s*ram|ram[:\s]*(\d+)/i) || query.match(/\b(2|4|6|8|12|16|24|32|64)\s*gb(?!\s*(?:storage|ssd|hdd))/i);
      const parsedRam = ramMatch ? parseInt(ramMatch[1] || ramMatch[2]) : formData.ram_gb;
      
      // Parse screen size (e.g., "14 inch", "15.6\"") - must have inch/inches/"
      const screenMatch = query.match(/(\d+(?:\.\d+)?)\s*(?:inch|inches|")/i);
      const parsedScreen = screenMatch ? parseFloat(screenMatch[1]) : formData.screen_inches;
      
      // Parse storage - must have storage/ssd/hdd keyword
      const storageMatch = query.match(/(\d+)\s*(?:gb|tb)\s*(?:storage|ssd|hdd)/i) ||
                          query.match(/(?:storage|ssd|hdd)[:\s]*(\d+)\s*(?:gb|tb)?/i);
      let parsedStorage = formData.storage_gb;
      if (storageMatch) {
        parsedStorage = parseInt(storageMatch[1]);
        if (query.includes('tb') && parsedStorage < 10) parsedStorage *= 1024;
      }
      
      // Parse weight
      const weightMatch = query.match(/(\d+(?:\.\d+)?)\s*(?:kg)/i);
      const parsedWeight = weightMatch ? parseFloat(weightMatch[1]) : formData.weight_kg;
      
      // Detect GPU
      const hasNvidia = query.includes('nvidia') || query.includes('geforce') || query.includes('rtx') || query.includes('gtx');
      const hasAmdGpu = query.includes('radeon');
      const gpuBrand = hasNvidia ? 'Nvidia' : hasAmdGpu ? 'AMD' : formData.gpu_brand;
      
      // Detect CPU
      const hasIntel = query.includes('intel') || query.includes('core i');
      const hasAmdCpu = query.includes('amd') || query.includes('ryzen');
      const cpuBrand = hasIntel ? 'Intel' : hasAmdCpu ? 'AMD' : formData.cpu_brand;
      
      // Features
      const hasSsd = !query.includes('hdd') && (query.includes('ssd') || formData.has_ssd);
      const hasTouchscreen = query.includes('non-touch') || query.includes('no touch') ? false : query.includes('touch') || formData.touchscreen;
      
      const laptopData = {
        company: brand,
        type_name: laptopType,
        ram_gb: parsedRam,
        storage_gb: parsedStorage,
        screen_inches: parsedScreen,
        weight_kg: parsedWeight,
        os: brand === 'Apple' ? 'macOS' : formData.os,
        resolution: formData.resolution,
        cpu_family: options?.cpu_families.find(f => f.startsWith(cpuBrand + ' ') && query.includes(f.toLowerCase().slice(cpuBrand.length + 1))) ?? (cpuBrand === formData.cpu_brand ? formData.cpu_family : undefined),
        gpu_family: gpuBrand === formData.gpu_brand ? formData.gpu_family : undefined,
        cpu_brand: cpuBrand,
        gpu_brand: gpuBrand,
        has_ssd: hasSsd,
        touchscreen: hasTouchscreen,
        ips_panel: formData.ips_panel
      };
      
      try {
        const result = await predict(laptopData);
        const specsList = [
          `${parsedRam}GB RAM`,
          `${parsedStorage}GB ${hasSsd ? 'SSD' : 'HDD'}`,
          `${parsedScreen}" screen`,
          gpuBrand !== 'Intel' ? `${gpuBrand} GPU` : null,
          cpuBrand !== 'Intel' ? `${cpuBrand} CPU` : null
        ].filter(Boolean).join(', ');
        
        response = `For a ${brand} ${laptopType} (${specsList}), the predicted price is approximately €${result.predicted_price.toLocaleString()}.\n\nHistorical estimate using ${result.model_used}. Test MAE was ${money(result.test_mae)}. Unspecified settings use the form defaults.`;
      } catch {
        response = `I couldn't get a prediction right now. Please use the prediction form above to get an accurate price estimate for your ${brand} laptop configuration.`;
      }
    }
    else if (query.includes('ram') || query.includes('memory')) {
      response = 'RAM affects multitasking. To explore its effect on the estimate, change RAM in the form while keeping the other specifications fixed.';
    }
    else if (query.includes('gpu') || query.includes('graphics')) {
      response = 'Graphics families can have different price estimates. Compare two cards in the form with all other settings held constant.';
    }
    else if (query.includes('help') || query.includes('what can you')) {
      response = `I can help you with:\n\n1. "What's the price of Dell 16gb ram 512gb ssd?" - Estimate a historical price\n2. "HP Envy 14 inch 16gb price" - Specific models\n3. "Which model is best?" - Compare ML algorithms\n4. "Compare models" - See detailed comparison\n5. "RAM effects" or "GPU importance" - Learn about specs\n\nJust describe the laptop you want and I'll predict the price!`;
    }
    else {
      // Default - try to predict based on any specs mentioned
      response = `I can predict laptop prices! Just ask me something like:\n\n• "What's the price of a Dell laptop with 16gb ram?"\n• "How much for HP Envy 14 inch 512gb ssd?"\n• "Apple MacBook 8gb price"\n• "Gaming laptop with RTX GPU price"\n\nOr ask me "Which model is best?" to compare our ML algorithms!`;
    }
    
    // Remove typing indicator and add response
    setChatMessages(prev => {
      const filtered = prev.filter(m => m.text !== "Thinking...");
      return [...filtered, {
        text: response,
        isBot: true,
        time: new Date().toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})
      }];
    });
  };
  const prior = metrics.before[metrics.before_best];
  const scale = Math.max(...ranked.map(([, m]) => m.cv_mae));
  return (
    <div className="app" id="overview">
      <header className="header">
        <a className="logo" href="#overview">
          <svg width="36" height="36" viewBox="0 0 36 36" fill="none" aria-hidden="true">
            <rect x="3" y="6" width="30" height="21" rx="4" stroke="currentColor" strokeWidth="2.4"/>
            <path d="M1 31H35M9 21l6-6 5 4 7-8" stroke="currentColor" strokeWidth="2.5" strokeLinejoin="round" />
          </svg>
          <span>Laptop<b>ML</b></span>
        </a>
        <nav className="nav" aria-label="Section links">
          <a href="#research">Findings</a>
          <a href="#models-section">Models</a>
          <a href="#prediction-section">Predict</a>
          <a href="#chat-section">Assistant</a>
        </nav>
        <button className="present-btn" onClick={()=>window.dispatchEvent(new Event('present-research'))}>
          <svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6">
            <rect x="2" y="3" width="16" height="11" rx="2"/><path d="M10 14v4M6 18h8M8 6l4 2.5L8 11Z"/>
          </svg>
          Present
        </button>
      </header>
      <main>
        <section className="intro">
          <div>
            <div className="eyebrow">Machine learning · Regression</div>
            <h1>Laptop price<br/><span>prediction</span></h1>
            <p>How closely can hardware specifications predict a laptop’s listed price? We tested four algorithms against a median baseline using the 2020 catalogue.</p>
            <div className="hero-buttons">
              <a href="#research" className="btn btn-primary">Explore findings ↓</a>
              <a href="#prediction-section" className="btn btn-secondary">Predict a price →</a>
            </div>
          </div>
          <Laptop/>
        </section>
        <section aria-label="Study summary" className="overview-stats">
          <div><strong>{metrics.clean_samples.toLocaleString('en-US')}</strong>Clean listings</div>
          <div><strong>{metrics.training_samples.toLocaleString('en-US')} / {metrics.test_samples}</strong>Training / test rows</div>
          <div><strong>{money(metrics.test.mae)}</strong>Test MAE</div>
          <div><strong>{metrics.test.r2.toFixed(3)}</strong>Test R²</div>
        </section>
        <Research data={metrics}/>
        <details className="methods">
          <summary>Dataset and evaluation method</summary>
          <p>We removed {metrics.raw_samples-metrics.clean_samples} duplicate rows from {metrics.raw_samples.toLocaleString('en-US')} listings in the <a target="_blank" rel="noreferrer" href="https://www.kaggle.com/datasets/muhammetvarl/laptop-price">Kaggle Laptop Price dataset ↗</a>. Prices are in euros. The listings describe a historical market and may differ from current local prices.</p>
          <p>We kept identical configurations together, reserved {metrics.test_samples} rows for testing, and fitted encoding and scaling separately inside each training fold. Seed {metrics.seed} fixes the split and random model settings.</p>
          <p>MAE is the average size of the price error. RMSE gives large misses more weight. Lower values are better for both. R² measures explained variation, with 1 indicating a perfect fit.</p>
        </details>
      <section id="models-section" className="chart-card tuning">
        <h2 className="section-title">Before and after tuning</h2>
        <p>Each pair shows the original score followed by the tuned score. The gap is validation MAE minus training MAE. Check validation error alongside the gap to spot underfitting.</p>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Original and tuned model scores">
          <table>
            <thead><tr><th scope="col">Model</th><th scope="col">Training MAE</th>
              <th scope="col">Validation MAE</th><th scope="col">Gap</th>
              <th scope="col">Validation RMSE</th><th scope="col">Validation R²</th></tr></thead>
            <tbody>
              {ranked.map(([key, m]) => (
                <tr key={key} className={key === metrics.best_model ? 'chosen' : ''}>
                  <th scope="row">{m.name}
                    <small>{key === 'baseline' ? 'Fixed reference' : key === metrics.best_model ? 'Selected' : ''}</small>
                  </th>
                  {(['train_mae', 'cv_mae', 'mae_gap', 'cv_rmse', 'cv_r2'] as const).map(field => {
                    const old = metrics.before[key][field];
                    const value = m[field];
                    const fmt = field === 'cv_r2' ? (n: number) => n.toFixed(3) : money;
                    return <td key={field}>
                      <span>{fmt(old)}</span> <span aria-label="to">→</span> <strong>{fmt(value)}</strong>
                    </td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <details>
          <summary>How we tuned the models</summary>
          <p>We used {metrics.folds} grouped folds for comparison. Within each training fold we used {metrics.tuning.inner_folds} grouped folds to select the smallest absolute gap within {Math.round(metrics.tuning.tolerance * 100)}% of the lowest error. We repeated the search on all training rows for these final settings.</p>
          {Object.entries(metrics.tuning.history).map(([key, trace]) =>
            <p key={key}><strong>{metrics.models[key].name}</strong> · {Object.entries(trace.final_search.choice)
              .map(([name, v]) => name.replaceAll('_', ' ') + ' = ' + (v ?? 'None')).join(' · ')}</p>)}
        </details>
      </section>

      <section className="charts-grid">
        <div className="chart-card">
          <div className="card-header"><h2 className="card-title">Mean absolute error after tuning</h2></div>
          <div className="metrics-chart">
            {ranked.map(([key, m]) => (
              <div key={key}>
                <div className="score-row"><span>{m.name}</span><span>{money(m.train_mae)} / {money(m.cv_mae)}</span></div>
                <div className="metric-bars">
                  <div className="bar-container"><div className="bar rf" style={{width: (100*m.train_mae/scale)+'%'}} /></div>
                  <div className="bar-container"><div className="bar gb" style={{width: (100*m.cv_mae/scale)+'%'}} /></div>
                </div>
              </div>
            ))}
          </div>
          <div className="chart-legend">
            <div className="legend-item"><div className="legend-dot rf"/>Training</div>
            <div className="legend-item"><div className="legend-dot gb"/>Validation</div>
          </div>
        </div>
        <div className="chart-card">
          <div className="card-header"><h2 className="card-title">Test results on the same {metrics.test_samples} laptops</h2></div>
          <p>Before · {prior.name}<br/>After · {selected.name}</p>
          <div className="model-metrics test-scores">
            {([[money(metrics.before_test.mae), money(metrics.test.mae), 'Test MAE'],
              [money(metrics.before_test.rmse), money(metrics.test.rmse), 'Test RMSE'],
              [metrics.before_test.r2.toFixed(3), metrics.test.r2.toFixed(3), 'Test R²'],
              [money(prior.mae_gap), money(selected.mae_gap), 'Validation − train MAE']]
            ).map(([old, value, label]) => <div className="metric-box" key={label}>
              <div className="metric-label">{label}</div>
              <div className="metric-label">Before {old}</div>
              <div className="metric-value">{value}</div>
            </div>)}
          </div>
          <p>Among models within 1% of the lowest validation MAE, we chose the smallest absolute gap. The test rows stayed out of training and tuning. These scores reuse the original test split.</p>
        </div>
      </section>

      {/* Prediction Form */}
      <section id="prediction-section" className="prediction-section">
        <h2 className="section-title">Predict a laptop price</h2>
        
        <p className="section-intro">Estimates reflect the historical catalogue. Change a specification to see how the model responds.</p>
        {!options ? <div className="card server-note" role="status">
          {loading ? 'Connecting to the prediction server…' : <>
            Saved research is available. Start the prediction server on port 8001 for live estimates.
            <button className="small-action" onClick={()=>{setLoading(true);retry(n=>n+1)}}>Reconnect</button>
          </>}
        </div> : <div className="card">
          <fieldset className="form-grid" disabled={predicting}>
            <div className="form-group">
              <label className="form-label" htmlFor="company">Brand</label>
              <select id="company"
                className="form-select"
                value={formData.company}
                onChange={(e) => setFormData({...formData, company: e.target.value})}
              >
                {options?.companies.map(company => (
                  <option key={company} value={company}>{company}</option>
                ))}
              </select>
            </div>
            
            <div className="form-group">
              <label className="form-label" htmlFor="type">Type</label>
              <select id="type"
                className="form-select"
                value={formData.type_name}
                onChange={(e) => setFormData({...formData, type_name: e.target.value})}
              >
                {options?.type_names.map(type => (
                  <option key={type} value={type}>{type}</option>
                ))}
              </select>
            </div>
            
            <div className="form-group">
              <label className="form-label" htmlFor="cpu">Processor</label>
              <select id="cpu"
                className="form-select"
                value={formData.cpu_family}
                onChange={e => setFormData({...formData, cpu_brand: e.target.value.split(' ')[0], cpu_family: e.target.value})}
              >
                {options.cpu_families.map(cpu => <option key={cpu}>{cpu}</option>)}
              </select>
            </div>
            
            <div className="form-group">
              <label className="form-label" htmlFor="gpu">Graphics Card</label>
              <select id="gpu"
                className="form-select"
                value={formData.gpu_family}
                onChange={e => setFormData({...formData, gpu_brand: e.target.value.split(' ')[0], gpu_family: e.target.value})}
              >
                {options.gpu_families.map(gpu => <option key={gpu}>{gpu}</option>)}
              </select>
            </div>
            
            <div className="form-group">
              <label className="form-label" htmlFor="ram">RAM</label>
              <select id="ram" className="form-select" value={formData.ram_gb}
                onChange={e => setFormData({...formData, ram_gb: Number(e.target.value)})}>
                {options.ram_options.map(n => <option key={n} value={n}>{n} GB</option>)}
              </select>
            </div>
            <div className="form-group">
              <label className="form-label" htmlFor="storage">Total storage</label>
              <select id="storage" className="form-select" value={formData.storage_gb}
                onChange={e => setFormData({...formData, storage_gb: Number(e.target.value)})}>
                {options.storage_options.map(n => <option key={n} value={n}>{n} GB</option>)}
              </select>
            </div>
            <div className="form-group">
              <label className="form-label" htmlFor="screen">Screen Size (inches)</label>
              <input id="screen"
                type="number" 
                className="form-input"
                value={formData.screen_inches || ''} min="10.1" max="18.4"
                step="0.1"
                onChange={(e) => setFormData({...formData, screen_inches: parseFloat(e.target.value)})}
              />
            </div>
            
            <div className="form-group">
              <label className="form-label" htmlFor="weight">Weight (kg)</label>
              <input id="weight"
                type="number" 
                className="form-input"
                value={formData.weight_kg || ''} min="0.69" max="4.7"
                step="0.01"
                onChange={(e) => setFormData({...formData, weight_kg: parseFloat(e.target.value)})}
              />
            </div>
            
            <div className="form-group">
              <label className="form-label" htmlFor="os">Operating System</label>
              <select id="os"
                className="form-select"
                value={formData.os}
                onChange={(e) => setFormData({...formData, os: e.target.value})}
              >
                {options?.operating_systems.map(os => (
                  <option key={os} value={os}>{os}</option>
                ))}
              </select>
            </div>
            <div className="form-group">
              <label className="form-label" htmlFor="resolution">Screen resolution</label>
              <select className="form-select" id="resolution" value={formData.resolution}
                onChange={e => setFormData({...formData, resolution: e.target.value})}>
                {options.resolutions.map(r => <option key={r}>{r}</option>)}
              </select>
            </div>
          </fieldset>
          <fieldset className="toggle-group" disabled={predicting}>
            <label className="toggle">
              <input 
                type="checkbox" 
                checked={formData.has_ssd}
                onChange={(e) => setFormData({...formData, has_ssd: e.target.checked})}
              />
              <div className="toggle-switch"></div>
              <span>SSD Storage</span>
            </label>
            
            <label className="toggle">
              <input 
                type="checkbox" 
                checked={formData.touchscreen}
                onChange={(e) => setFormData({...formData, touchscreen: e.target.checked})}
              />
              <div className="toggle-switch"></div>
              <span>Touchscreen</span>
            </label>
            
            <label className="toggle">
              <input 
                type="checkbox" 
                checked={formData.ips_panel}
                onChange={(e) => setFormData({...formData, ips_panel: e.target.checked})}
              />
              <div className="toggle-switch"></div>
              <span>IPS Panel</span>
            </label>
          </fieldset>
          
          <div className="form-actions">
            <button 
              className="btn btn-primary" 
              onClick={() => submit(false)}
              disabled={predicting}
              style={{ flex: 1 }}
            >
              {predicting ? 'Predicting...' : 'Predict price'}
            </button>
            <button 
              className="btn btn-secondary" 
              onClick={() => submit(true)}
              disabled={predicting}
              style={{ flex: 1 }}
            >
              Compare all models
            </button>
          </div>
        </div>}
        <div id="estimate-output" aria-live="polite">
        {error && <p role="alert">{error}</p>}
        {prediction && (
          <div className="prediction-result animate-fade-in">
            <div className="result-title">Predicted Laptop Price</div>
            <div className="result-price">{money(prediction.predicted_price)}</div>
            <div className="result-info">
              <div className="result-info-item">
                <div className="result-info-value">{prediction.model_used}</div>
                <div className="result-info-label">Model Used</div>
              </div>
              <div className="result-info-item">
                <div className="result-info-value">{prediction.test_r2.toFixed(3)}</div>
                <div className="result-info-label">Test R²</div>
              </div>
              <div className="result-info-item">
                <div className="result-info-value">{money(prediction.test_mae)}</div>
                <div className="result-info-label">Test MAE</div>
              </div>
            </div>
          </div>
        )}
        
        {/* Comparison Result */}
        {comparison && (
          <div className="models-grid animate-fade-in" style={{ marginTop: '2rem' }}>
            {ranked.map(([key, model]) => (
              <div key={key} className={`model-card ${comparison.best_model === key ? 'best' : ''}`}>

                <div className="model-name">{model.name}</div>
                <div className="metric-label">Before {money(comparison.before_predictions[key])} · After tuning</div>
                <div className="result-price" style={{fontSize: '2rem'}}>{money(comparison.predictions[key])}</div>
                <div className="model-desc">Validation MAE {money(model.cv_mae)} · RMSE {money(model.cv_rmse)} · R² {model.cv_r2.toFixed(3)}</div>
              </div>
            ))}
          </div>
        )}
        </div>
      </section>

      {/* Chat Section */}
      <section id="chat-section" className="chat-section">
        <h2 className="section-title">Project assistant</h2>
        <p style={{ color: 'var(--text-secondary)', marginBottom: '1.5rem' }}>
          Use the prompts below or ask about the results and laptop prices.
        </p>
        
        <div className="chat-container">
          <div className="chat-header">

            <div>
              <div style={{ fontWeight: 600 }}>LaptopML Assistant</div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <div className="chat-status" style={{background:options ? '#44dcbe' : '#f9b670'}}></div>
                {options ? 'Prediction server connected' : 'Saved research only'}
              </div>
            </div>
          </div>
          
          <div className="prompts">
            {['How accurate is the model?', 'Which features are most important?', 'Compare models', 'Did tuning reduce overfitting?'].map(q =>
              <button key={q} onClick={()=>handleChatSend(q)}>{q}</button>)}
          </div>
          <div className="chat-messages" role="log" ref={log}>
            {chatMessages.map((msg, idx) => (
              <div key={idx} className={`message ${msg.isBot ? 'bot' : 'user'}`}>
                {msg.text}
                <div className="message-time">{msg.time}</div>
              </div>
            ))}
          </div>
          
          <div className="chat-input-container">
            <input 
              type="text" 
              className="chat-input"
              placeholder="Ask about laptop predictions..."
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              aria-label="Ask the project assistant"
              onKeyDown={(e) => e.key === 'Enter' && handleChatSend()}
            />
            <button className="chat-send" aria-label="Send question" onClick={()=>handleChatSend()}>
              ➤
            </button>
          </div>
        </div>
      </section>
      </main>
    </div>
  );
}

export default App;
