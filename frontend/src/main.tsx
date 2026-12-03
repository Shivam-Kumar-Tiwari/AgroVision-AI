import { lazy, StrictMode, Suspense, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, NavLink, Navigate, Route, Routes, useLocation } from 'react-router'
import { Activity, BarChart3, BookOpen, ChartNoAxesCombined, CircleHelp, LayoutDashboard, Leaf, Menu, ScanLine, X } from 'lucide-react'
import { browserInference, type Experiments, useApi } from './api'
import { Dashboard } from './pages/Dashboard'
import { Detection } from './pages/Detection'
import { About, Library } from './pages/Library'
import './style.css'

const Analytics = lazy(() => import('./pages/Research').then((page) => ({ default: page.Analytics })))
const Comparison = lazy(() => import('./pages/Research').then((page) => ({ default: page.Comparison })))

const navigation = [
  { path: '/', title: 'Overview', icon: LayoutDashboard },
  { path: '/detect', title: 'Leaf detection', icon: ScanLine },
  { path: '/comparison', title: 'Model comparison', icon: BarChart3 },
  { path: '/analytics', title: 'Analytics', icon: ChartNoAxesCombined },
  { path: '/library', title: 'Disease library', icon: BookOpen },
  { path: '/about', title: 'About the project', icon: CircleHelp },
]

function App() {
  const inventory = useApi<Experiments>('/experiments')
  const [selected, setSelected] = useState('')
  const experiments = inventory.data?.experiments ?? []
  const experiment = experiments.find((item) => item.id === selected)
    ?? experiments.find((item) => item.id === inventory.data?.default_id)
  const experimentId = experiment?.id
  const { pathname } = useLocation()
  const [sidebar, setSidebar] = useState<boolean | null>(null)
  const status = browserInference
    ? inventory.loading ? 'Loading research data' : inventory.data ? 'Research data ready' : 'Research data unavailable'
    : inventory.loading ? 'Connecting' : inventory.data ? 'API online' : 'API offline'
  const context = navigation.find((item) => item.path === pathname)?.title ?? 'Overview'
  return <>
    <a className="skip-link" href="#main">Skip to content</a>
    <div className={`shell ${sidebar === null ? '' : sidebar ? 'nav-open' : 'nav-closed'}`}>
      {sidebar && <button className="nav-scrim" onClick={() => setSidebar(false)} aria-label="Close navigation" />}
      <aside className="sidebar" id="navigation">
        <NavLink to="/" className="brand" onClick={() => setSidebar(null)}><span className="brand-icon"><Leaf size={22} /></span><span>AgroVision <em>AI</em></span></NavLink>
        <div className="side-group">WORKSPACE</div>
        <nav aria-label="Workspace">
          {navigation.map(({ path, title, icon: Icon }, index) => <div key={path}>
            {index === 4 && <div className="side-group second-group">RESOURCES</div>}
            <NavLink end={path === '/'} to={path} onClick={() => setSidebar(null)}><Icon size={18} />{title}</NavLink>
          </div>)}
        </nav>
        <div className="side-footer"><span className="side-activity"><Activity size={17} /></span><div>{browserInference ? 'Browser edition' : 'Local workspace'}<small>{browserInference ? 'On-device inference' : 'CPU inference'}</small></div></div>
      </aside>
      <div className="work">
        <header className="topbar">
          <button className="icon-button" aria-label={sidebar ? 'Close navigation' : 'Toggle navigation'} aria-controls="navigation" onClick={() => setSidebar((open) => open === null ? window.innerWidth < 900 : !open)}>{sidebar ? <X size={18} /> : <Menu size={18} />}</button>
          <span className="breadcrumb"><span>Workspace</span><i>/</i>{context}</span>
          <div className="top-controls">
            {experiments.length > 0 && <label className="experiment-control">Experiment
              <select aria-label="Experiment" value={experimentId ?? ''} onChange={(event) => setSelected(event.target.value)}>
                {experiments.map((item) => <option key={item.id} value={item.id}>{item.mode}</option>)}
              </select>
            </label>}
            <span className="system-status"><span className={`dot ${inventory.data ? 'online' : ''}`} /><span>{status}</span></span>
          </div>
        </header>
        <main id="main" className="main-content" tabIndex={-1}>
          <Suspense fallback={<p role="status">Loading page…</p>}><Routes>
            <Route path="/" element={<Dashboard experimentId={experimentId} />} />
            <Route path="/detect" element={<Detection key={experimentId} experiment={experiment} />} />
            <Route path="/comparison" element={<Comparison experimentId={experimentId} experiments={experiments} />} />
            <Route path="/analytics" element={<Analytics key={experimentId} experimentId={experimentId} />} />
            <Route path="/library" element={<Library experimentId={experimentId} />} />
            <Route path="/about" element={<About />} />
            <Route path="*" element={<Navigate replace to="/" />} />
          </Routes></Suspense>
        </main>
      </div>
    </div>
  </>
}

createRoot(document.getElementById('root')!).render(<StrictMode><BrowserRouter><App /></BrowserRouter></StrictMode>)
