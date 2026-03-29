import { useParams } from 'react-router-dom';

export default function ExperimentDashboard() {
  const { id } = useParams<{ id: string }>();

  return (
    <div className="p-8">
      <h1 className="text-2xl font-bold">Experiment Dashboard</h1>
      <p className="mt-2 text-gray-600">Viewing experiment: {id}</p>
    </div>
  );
}
