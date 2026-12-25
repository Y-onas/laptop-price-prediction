// A perspective view of the laptop, with a parametric wave drawn inside the display.
export default function Laptop() {
  const lines = Array.from({length:46},(_,j)=>{
    const t = j/45
    return Array.from({length:82},(_,i)=>{
      const x = i/81
      const y = 137 + 86*t + 40*Math.sin(x*5.6+t*2.9)
        - 68*Math.exp(-((x-.32-.27*t)**2)/.037)
        + 13*Math.sin(x*11+t*3)
      return (i===0?'M':'L')+(x*438).toFixed(1)+' '+y.toFixed(1)
    }).join(' ')
  })
  return <svg className="laptop-art" aria-hidden="true" viewBox="0 0 650 425">
    <defs>
      <linearGradient id="rim" x2=".87" y2=".9">
        <stop stopColor="#b6d7e6"/><stop offset=".35" stopColor="#41607e"/><stop offset=".65" stopColor="#c0c7df"/><stop offset="1" stopColor="#3c6184"/>
      </linearGradient>
      <linearGradient id="body" x2=".85" y2=".4">
        <stop stopColor="#6a8ba9"/><stop offset=".56" stopColor="#20314d"/><stop offset="1" stopColor="#56829d"/>
      </linearGradient>
      <linearGradient id="wave">
        <stop stopColor="#427df8"/><stop offset=".33" stopColor="#62ffed"/><stop offset=".57" stopColor="#34cfe1"/><stop offset=".83" stopColor="#8d71ff"/><stop offset="1" stopColor="#eb99ff"/>
      </linearGradient>
      <radialGradient id="sky" cx=".5" cy=".53" r=".7">
        <stop stopColor="#143660"/><stop offset="1" stopColor="#030a18"/>
      </radialGradient>
      <pattern id="grid" width="18" height="18" patternUnits="userSpaceOnUse"><circle cx="3" cy="3" r=".8" fill="#b8e8ff" opacity=".35"/></pattern>
      <clipPath id="inside"><rect width="438" height="262" rx="5"/></clipPath>
    </defs>
    <g transform="matrix(.945 -.093 -.044 .996 176 72)">
      <rect x="-13" y="-15" width="465" height="297" rx="18" fill="url(#rim)"/>
      <rect x="-11" y="-12" width="461" height="292" rx="16" fill="#070d17"/>
      <rect width="438" height="262" rx="5" fill="url(#sky)"/>
      <rect width="438" height="262" rx="5" fill="url(#grid)"/>
      <circle cx="220" cy="-6" r="2" fill="#4a6785"/>
      <g clipPath="url(#inside)" stroke="url(#wave)" fill="none">
        {lines.map((d,i)=><path key={i} d={d} strokeWidth={i%8===0?1.85:1.1} opacity={0.95-i*.011}/>)}
      </g>
    </g>
    <path d="M155 352L590 309 475 384Q470 388 461 389L25 408Q12 408 12 397Z" fill="#14253b"/>
    <path d="M155 345L590 302 475 377Q468 381 454 382L20 401Q8 400 14 395Z" fill="url(#body)" stroke="url(#rim)" strokeWidth="1.6"/>
    <g transform="matrix(1 -.084 -1.38 .65 167 347)">
      {Array.from({length:5},(_,j)=><g key={j}>
        {Array.from({length:15},(_,i)=><rect key={i} x={i*25} y={j*9} width="22" height="7" rx="1.5" fill="#0c192b" stroke="#6b8ba4" strokeWidth=".4"/>)}
      </g>)}
    </g>
    <path d="M212 371L335 362 299 381 175 387Z" stroke="#7d93ab" fill="#263a54"/>
    <path d="M15 400L456 381Q466 381 474 377" stroke="#9cbbd6" strokeWidth="2" fill="none"/>
  </svg>
}
