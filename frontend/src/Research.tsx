import {useEffect, useRef, useState} from 'react'
import type {MetricsData} from './api'

const euro = (v: number) => '€' + v.toFixed(2)
const labels = ['Prediction accuracy', 'Feature importance', 'Model selection', 'Overfitting']
type Report = {data: MetricsData}

function Importance({data}: Report) {
  const [details, setDetails] = useState(false)
  const rows = data.research.importance
  const lo = Math.min(0,...rows.map(r => r.mean - r.sd))
  const hi = Math.max(...rows.map(r => r.mean + r.sd))
  const x = (v: number) => (v - lo) / (hi - lo) * 100
  return <figure className="importance">
    <figcaption>Feature importance
      <button className="small-action" aria-pressed={details} onClick={() => setDetails(!details)}>
        {details ? 'Hide SD values' : 'Show SD values'}
      </button>
    </figcaption>
    <p>Increase in validation MAE after shuffling · euros</p>
    <ol>
      {rows.map(({label, mean, sd}) =>
        <li key={label} title={label + ' · Mean ' + euro(mean) + ' · Fold SD ' + euro(sd)}>
          <span>{label}</span>
          <span className="track" aria-hidden="true">
            <i style={{left: x(Math.min(0,mean))+'%',width: Math.abs(x(mean)-x(0))+'%'}}/>
            <b style={{left:x(mean-sd)+'%',width:x(mean+sd)-x(mean-sd)+'%'}}/>
          </span>
          <strong>{euro(mean)}{details && <small> ± {euro(sd)}</small>}</strong>
        </li>)}
    </ol>
    <div className="figure-note"><i className="whisker"/> One standard deviation across {data.folds} folds</div>
  </figure>
}

function Scatter({data}: Report) {
  const points = data.research.test_points
  const step = Math.ceil(Math.max(...points.flat()) / 4 / 500) * 500
  const ticks = [0,1,2,3,4]
  const x = (v:number) => 60 + v / (4*step) * 480
  const y = (v:number) => 263 - v / (4*step) * 240
  return <figure>
    <figcaption>Predicted vs. listed prices</figcaption>
    <p>Each point represents one of the {points.length} test laptops.</p>
    <svg className="scatter" viewBox="0 0 578 325" role="img" aria-label="Actual and predicted prices in euros. Several expensive laptops fall below the line of perfect predictions.">
      <text x="6" y="13">Predicted (€)</text>
      {ticks.map(n => <g key={n}>
        <path d={`M60 ${y(n*step)}H540 M${x(n*step)} 23V263`} stroke="#324456" fill="none"/>
        <text x="49" y={y(n*step)+5} textAnchor="end">{n*step}</text>
        <text x={x(n*step)} y="285" textAnchor="middle">{n*step}</text>
      </g>)}
      <path d="M60 263L540 23" stroke="#f9b670" strokeDasharray="6 5" strokeWidth="2"/>
      {points.map(([a,b],i) => <circle key={i} cx={x(a)} cy={y(b)} r={3.6} fill="#45dfcf" opacity=".72">
        <title>Listed {euro(a)} · Predicted {euro(b)}</title>
      </circle>)}
      <text x="300" y="316" textAnchor="middle">Listed price (€)</text>
    </svg>
    <div className="figure-note"><i className="line-key"/> Perfect prediction · points below the line are underestimates</div>
  </figure>
}

function ModelBars({data, gap}: Report & {gap: boolean}) {
  const order = Object.keys(data.models).sort((a,b) => data.models[a].cv_mae-data.models[b].cv_mae)
  const field = gap ? 'mae_gap' : 'cv_mae'
  const max = Math.max(...order.flatMap(k => [data.before[k][field],data.models[k][field]]).map(Math.abs))
  return <figure>
    <figcaption>{gap ? 'Training–validation gap' : 'Validation error by model'}</figcaption>
    <p>{gap ? 'Validation MAE minus training MAE, in euros' : 'Average absolute error across five folds, in euros'}</p>
    <div className="pairs">
      {order.map(key => <div key={key}>
        <strong>{data.models[key].name}</strong>
        {[data.before[key][field],data.models[key][field]].map((val,i) =>
          <div key={i}><span><i style={{width:Math.abs(val)/max*100+'%'}}/></span>
            <span><span className="sr-only">{i ? 'After' : 'Before'}</span>{euro(val)}</span></div>)}
      </div>)}
    </div>
    <div className="figure-note"><i className="key original"/> Before tuning <i className="key"/> After tuning</div>
  </figure>
}

function Findings({data, index}:Report & {index:number}) {
  const {models,before, research, test, best_model, before_best} = data
  const chosen = models[best_model]
  const rf = models.random_forest
  const gb = models.gradient_boosting
  const amount = (label:string) => euro(research.importance.find(row => row.label===label)!.mean)
  const answers = [
    {
      title:'How accurately can machine learning predict laptop prices?',
      result:euro(test.mae), description:'mean absolute error on the test set',
      answer:<>We tested {chosen.name} on {data.test_samples} laptops. Half of its estimates were within <strong>{euro(research.median_error)}</strong> of the listed price.</>,
      detail:<>Large misses raised the root mean squared error to {euro(test.rmse)}. Test R² was {test.r2.toFixed(3)}, which means the model explained about {(test.r2*100).toFixed(1)}% of the variation in these prices.</>,
      figure:<Scatter data={data}/>
    },
    {
      title:'Which specifications influence laptop prices the most?',
      result:research.importance[0].label, description:'most important input for '+chosen.name,
      answer:<>Shuffling RAM increased average error by <strong>{amount('RAM capacity')}</strong>. Processor brand and family came next ({amount('Processor (brand and family)')}), followed by screen size and pixel density ({amount('Screen size and pixel density')}).</>,
      detail:<>We shuffled each group {research.repeats} times per validation fold. The increase measures how much the model relies on that information. It cannot tell us the cost of an upgrade.</>,
      figure:<Importance data={data}/>
    },
    {
      title:'Which algorithm offers the best balance of prediction and generalization?',
      result:chosen.name, description:'selected after grouped cross-validation',
      answer:<>Among tuned models, Gradient Boosting had the lowest validation error at <strong>{euro(gb.cv_mae)}</strong>. Its gap was {euro(gb.mae_gap)}, compared with {euro(rf.mae_gap)} for Random Forest.</>,
      detail:<>The original {before[before_best].name} had the lowest validation MAE overall ({euro(before[before_best].cv_mae)}). On the same test laptops, MAE fell from {euro(data.before_test.mae)} to {euro(test.mae)}. We need fresh listings to confirm this small difference.</>,
      figure:<ModelBars data={data} gap={false}/>
    },
    {
      title:'How does tuning reduce overfitting?',
      result:euro(before.random_forest.mae_gap)+' → '+euro(rf.mae_gap), description:'Random Forest gap before and after tuning',
      answer:<>Limiting tree depth can keep a tree from memorizing training examples. The gap between validation and training error also narrowed for Gradient Boosting, from <strong>{euro(before.gradient_boosting.mae_gap)} to {euro(gb.mae_gap)}</strong>.</>,
      detail:<>Validation error rose slightly for both models. Switching from Random Forest to Gradient Boosting explains most of the overall gap reduction. A smaller gap alone cannot prove better predictions.</>,
      figure:<ModelBars data={data} gap/>
    },
  ]
  const active = answers[index]
  return <div className="finding" key={index}>
    <div className="finding-copy" aria-live="polite">
      <div className="eyebrow">Research question 0{index+1} / 04</div>
      <h3>{active.title}</h3>
      <div className="finding-stat">{active.result}</div>
      <div className="stat-caption">{active.description}</div>
      <p>{active.answer}</p>
      <p>{active.detail}</p>
    </div>
    {active.figure}
  </div>
}

export default function Research({data}:Report) {
  const [index,setIndex] = useState(1)
  const [slide,setSlide] = useState(0)
  const dialog = useRef<HTMLDialogElement>(null)
  const top = useRef<HTMLDivElement>(null)
  const open = (n:number) => {
    setSlide(n)
    dialog.current?.showModal()
    top.current?.scrollTo(0,0)
  }
  useEffect(() => {
    const present = () => open(0)
    // The active button can disappear when the chart changes. Keep keyboard
    // navigation available even if the browser then moves focus to the body.
    const navigate = (event: KeyboardEvent) => {
      if (!dialog.current?.open || event.ctrlKey || event.altKey || event.metaKey) return
      const direction = ['ArrowRight','PageDown'].includes(event.key) ? 1 :
        ['ArrowLeft','PageUp'].includes(event.key) ? -1 : 0
      if (!direction) return
      event.preventDefault()
      setSlide(current => Math.min(labels.length - 1, Math.max(0, current + direction)))
      top.current?.scrollTo(0,0)
    }
    window.addEventListener('keydown', navigate)
    window.addEventListener('present-research',present)
    return () => {
      window.removeEventListener('present-research',present)
      window.removeEventListener('keydown',navigate)
    }
  },[])
  const move = (n:number) => {
    setSlide(Math.min(3,Math.max(0,n)))
    top.current?.scrollTo(0,0)
  }
  return <section id="research" className="research">
    <div className="section-heading">
      <h2 className="section-title">Research findings</h2>
      <button className="small-action" onClick={() => open(index)}>Present this question ↗</button>
    </div>
    <div className="questions" role="group" aria-label="Research questions">
      {labels.map((s,n) => <button key={s} aria-pressed={index===n} onClick={()=>setIndex(n)}><span>0{n+1}</span>{s}</button>)}
    </div>
    <Findings data={data} index={index}/>
    <dialog ref={dialog} className="presenter" aria-label="Laptop price research presentation">
      <div className="stage">
        <div className="stage-top"><strong>LaptopML <span> / {labels[slide]}</span></strong>
          <button className="small-action" onClick={()=>dialog.current?.close()}>Exit <kbd>Esc</kbd></button>
        </div>
        <div ref={top} className="stage-content"><Findings data={data} index={slide}/></div>
        <div className="stage-controls">
          <button className="small-action" disabled={slide===0} onClick={()=>move(slide-1)}>← Back</button>
          <div>{labels.map((s,n)=><button key={s} aria-label={s} title={s} aria-pressed={slide===n} onClick={()=>move(n)}>0{n+1}</button>)}</div>
          <button className="small-action" onClick={()=>slide===3 ? dialog.current?.close() : move(slide+1)}>{slide===3 ? 'Finish' : 'Next →'}</button>
        </div>
      </div>
    </dialog>
  </section>
}
