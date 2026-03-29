import { BrowserRouter, Routes, Route } from 'react-router-dom';
import Upload from './pages/Upload';
import ExperimentDashboard from './pages/ExperimentDashboard';
import History from './pages/History';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Upload />} />
        <Route path="/experiment/:id" element={<ExperimentDashboard />} />
        <Route path="/history" element={<History />} />
      </Routes>
    </BrowserRouter>
  );
}
