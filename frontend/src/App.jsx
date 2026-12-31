import { useEffect } from 'react';
import { Link, NavLink, Route, Routes, useLocation } from 'react-router-dom';
import History from './pages/History.jsx';
import Home from './pages/Home.jsx';
import HowItWorks from './pages/HowItWorks.jsx';
import NewAssessment from './pages/NewAssessment.jsx';
import PolicyChat from './pages/PolicyChat.jsx';
import Result from './pages/Result.jsx';

const PAGES = [
  { to: '/', label: 'Home', end: true },
  { to: '/assess', label: 'New assessment' },
  { to: '/policy', label: 'Policy chat' },
  { to: '/history', label: 'History' },
  { to: '/how-it-works', label: 'How it works' },
];

export default function App() {
  const { pathname } = useLocation();
  useEffect(() => { window.scrollTo(0, 0); }, [pathname]);

  return (
    <div className="layout">
      <a className="skip" href="#content">Skip to content</a>
      <header className="topbar">
        <Link className="brand" to="/"><img src="/logo.svg" alt="" width="34" height="34" />LendWise</Link>
        <nav aria-label="Main">
          {PAGES.map(({ to, label, end }) => (
            <NavLink key={to} to={to} end={end}>{label}</NavLink>
          ))}
        </nav>
      </header>
      <main id="content" tabIndex={-1}>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/assess" element={<NewAssessment />} />
          <Route path="/assessments/:id" element={<Result />} />
          <Route path="/policy" element={<PolicyChat />} />
          <Route path="/history" element={<History />} />
          <Route path="/how-it-works" element={<HowItWorks />} />
          <Route path="*" element={<h1>Page not found</h1>} />
        </Routes>
      </main>
    </div>
  );
}
