import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { 
  CarFront, BrainCircuit, Activity, RefreshCw, Play, 
  BarChart2, PlusCircle, MinusCircle, Zap 
} from 'lucide-react';
import './index.css';

const API_URL = 'http://localhost:8000';

function App() {
  // State
  const [gridData, setGridData] = useState(null);
  const [path, setPath] = useState([]);
  const [stats, setStats] = useState(null);
  const [comparisonData, setComparisonData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [parkedCars, setParkedCars] = useState([]);
  const [occupancyRate, setOccupancyRate] = useState(0);

  // ML/Utility State
  const [formData, setFormData] = useState({
    time_of_day: new Date().getHours(),
    day_of_week: new Date().getDay() === 0 ? 6 : new Date().getDay() - 1, // 0-6, Mon-Sun
    model_name: 'random_forest'
  });
  const [prediction, setPrediction] = useState(null);
  const [showPlots, setShowPlots] = useState(false);
  const [plotTimestamp, setPlotTimestamp] = useState(Date.now());

  // Manual Vehicle State (using only carId for guided flow)
  const [manualPos, setManualPos] = useState({ row: 0, col: 0, carId: '' });
  const [removeCarId, setRemoveCarId] = useState('');
  const [selectedAlgo, setSelectedAlgo] = useState('astar');



  useEffect(() => {
    handleGenerateGrid();
  }, []);

  // API Wrappers
  const handleGenerateGrid = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await axios.get(`${API_URL}/generate-grid`);
      setGridData(res.data);
      setParkedCars(res.data.parked_cars || []);
      setOccupancyRate(res.data.occupancy_rate || 0);
      setPath([]);
      setStats(null);
      setComparisonData(null);
    } catch (err) {
      setError("Cannot connect to backend. Make sure the server is running on port 8000.");
    }
    setLoading(false);
  };

  const handleRunSearch = async (algo) => {
    if (!gridData) return;
    setLoading(true);
    const targetAlgo = algo || selectedAlgo;
    try {
      const res = await axios.post(`${API_URL}/run-search`, { algorithm: targetAlgo });
      if (res.data.found) {
        setPath(res.data.path);
        setStats({ 
          cost: res.data.cost, 
          time: res.data.time, 
          algorithm: targetAlgo.toUpperCase(),
          carId: manualPos.carId 
        });
        return res.data;
      } else {
        alert("No path found.");
        setPath([]);
        return null;
      }
    } catch (err) { setError("Search failed."); return null; }
    finally { setLoading(false); }
  };

  const handleCompare = async () => {
    setLoading(true);
    try {
      const res = await axios.get(`${API_URL}/compare-algorithms`);
      setComparisonData(res.data);
      setPath([]); // Clear current path visualization
    } catch (err) { setError("Comparison failed."); }
    setLoading(false);
  };

  const handleSelectAlgoToPark = async (algo, result) => {
    if (!result || !result.found) return;
    const dest = result.path[result.path.length - 1];
    setPath(result.path);
    setStats({ 
      cost: result.cost, 
      time: result.time, 
      algorithm: algo.toUpperCase(),
      carId: manualPos.carId 
    });
    
    // Auto-park the car at the destination
    if (window.confirm(`Park car at (${dest[0]}, ${dest[1]}) using ${algo.toUpperCase()}?`)) {
      handleManualAction('add', dest[0], dest[1]);
    }
  };




  const handlePredict = async () => {
    try {
      const res = await axios.post(`${API_URL}/predict-availability`, { ...formData, occupancy_rate: occupancyRate });
      setPrediction(res.data);
    } catch (err) { setError("Prediction failed."); }
  };

  const handleGeneratePlots = async () => {
    setLoading(true);
    try {
      await axios.post(`${API_URL}/generate-plots`);
      setPlotTimestamp(Date.now()); // Force reload images
      setShowPlots(true);
    } catch (err) { setError("Plot generation failed."); }
    setLoading(false);
  };


  const handleManualAction = async (action, r, c) => {
    try {
      const row = r;
      const col = c;
      const endpoint = action === 'add' ? 'add-vehicle' : 'remove-vehicle';
      const payload = action === 'add' ? { row, col, car_id: manualPos.carId || null } : { row, col };
      const res = await axios.post(`${API_URL}/${endpoint}`, payload);
      setGridData({ ...gridData, grid: res.data.grid });
      setParkedCars(res.data.parked_cars);
      setOccupancyRate(res.data.occupancy_rate);
      if (action === 'add') setPath([]); // Clear path after parking
    } catch (err) { 
      const msg = err.response?.data?.detail || "Action failed: Check coordinates.";
      alert(msg); 
    }
  };

  const handleRemoveById = async () => {
    if (!removeCarId) return;
    try {
      const res = await axios.post(`${API_URL}/remove-vehicle-by-id`, { car_id: removeCarId });
      setGridData({ ...gridData, grid: res.data.grid });
      setParkedCars(res.data.parked_cars);
      setOccupancyRate(res.data.occupancy_rate);
      setRemoveCarId('');
    } catch (err) { alert(`Car ID ${removeCarId} not found.`); }
  };




  // Helper for grid cell classes
  const pathSet = new Set(path.map(p => `${p[0]},${p[1]}`));
  const getCellClass = (r, c, type) => {
    if (gridData?.start_pos[0] === r && gridData?.start_pos[1] === c) return 'cell-start';
    if (pathSet.has(`${r},${c}`)) return 'cell-path';
    switch(type) {
      case 1: return 'cell-obstacle';
      case 2: return 'cell-occupied';
      case 3: return 'cell-free';
      default: return 'cell-road';
    }
  };

  return (
    <div className="container">
      <header>
        <h1>Smart Parking AI <CarFront size={24} /></h1>
        <p>Dynamic Pathfinding & ML Prediction</p>
      </header>

      {error && <div className="error">{error}</div>}

      <main className="grid-layout">
        <section className="left">
          {/* Grid Visualizer */}
          <div className="panel grid-panel">
            <h3>Live Environment (10x10 State Space)</h3>
            {gridData && (
              <div className="grid" style={{ gridTemplateColumns: `repeat(${gridData.size}, 1fr)` }}>
                {gridData.grid.map((row, r) => row.map((cell, c) => (
                  <div 
                    key={`${r}-${c}`} 
                    className={`cell ${getCellClass(r, c, cell.type)}`}
                    title={cell.car_id || `(${r},${c})`}
                  >
                    {cell.car_id && <span className="car-tag">{cell.car_id}</span>}
                  </div>

                )))}
              </div>
            )}
            <div className="legend">
              <span className="l-item road">Road</span>
              <span className="l-item obs">Obstacle</span>
              <span className="l-item free">Free Slot</span>
              <span className="l-item occ">Occupied</span>
              <span className="l-item path">Path</span>
            </div>
          </div>

          {/* New Flow: Comparison & Action */}
          <div className="panel">
            <h3>Step 1: Compare Algorithms</h3>

            <div className="car-input-row" style={{ marginBottom: '15px' }}>
              <input 
                type="text" 
                placeholder="Enter Car Number (e.g. 1234)" 
                style={{ width: '100%' }}
                value={manualPos.carId} 
                onChange={e => setManualPos({...manualPos, carId: e.target.value})} 
              />
            </div>
            <button className="full accent" onClick={handleCompare} disabled={loading}>
              <BarChart2 size={18} /> Run All Algorithms & Compare Paths
            </button>


            {comparisonData && (
              <div className="comparison-results" style={{ marginTop: '15px' }}>
                <h4>AI Pathfinding Results</h4>
                <div className="algo-grid" style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px', marginTop: '10px' }}>
                  {Object.entries(comparisonData).map(([algo, res]) => {
                    const dest = res.path.length > 0 ? res.path[res.path.length - 1] : null;
                    // Realistic time: Assume 30 seconds per step
                    const estMinutes = (res.cost * 30 / 60).toFixed(1);
                    
                    return (
                      <div key={algo} className="algo-card" style={{ 
                        padding: '12px', 
                        border: '1px solid var(--border)', 
                        borderRadius: '8px', 
                        fontSize: '0.8rem',
                        background: stats?.algorithm === algo.toUpperCase() ? '#eff6ff' : 'white'
                      }}>
                        <div style={{ fontWeight: 'bold', textTransform: 'uppercase', color: 'var(--primary)', marginBottom: '8px' }}>{algo}</div>
                        <div>Target Slot: <strong>{dest ? `Slot #${dest[0]*10 + dest[1]} (${dest[0]}, ${dest[1]})` : 'N/A'}</strong></div>
                        <div>Steps: <strong>{res.cost}</strong></div>
                        <div>Est. Time: <strong style={{ color: 'var(--accent)' }}>{estMinutes} mins</strong></div>
                        
                        <div style={{ display: 'flex', gap: '5px', marginTop: '10px' }}>
                          <button 
                            className="secondary" 
                            style={{ flex: 1, padding: '4px', fontSize: '0.7rem' }}
                            onClick={() => {
                              setPath(res.path);
                              setStats({ 
                                cost: res.cost, 
                                time: res.time, 
                                algorithm: algo.toUpperCase(),
                                carId: manualPos.carId
                              });
                            }}
                          >
                            Preview
                          </button>
                          <button 
                            style={{ flex: 1, padding: '4px', fontSize: '0.7rem' }}
                            onClick={() => handleSelectAlgoToPark(algo, res)}
                          >
                            Select
                          </button>

                        </div>

                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
          
          <div className="panel">
            <h3>Quick Removal</h3>
            <div className="row">
              <input 
                type="text" 
                placeholder="Remove by Car ID..." 
                value={removeCarId} 
                onChange={e => setRemoveCarId(e.target.value)} 
              />
              <button onClick={handleRemoveById} className="secondary"><MinusCircle size={14} /> Remove</button>
            </div>
            <button className="full secondary" onClick={handleGenerateGrid} style={{ marginTop: '10px' }}><RefreshCw size={16} /> Reset Random Grid</button>
          </div>


        </section>

        <section className="right">
          {/* AI/ML Explanation */}
          <div className="panel explanation">
            <h3>How AI Prediction Works</h3>
            <p style={{ fontSize: '0.85rem', lineHeight: '1.4' }}>
              We use a <strong>Synthetic Dataset</strong> of 5,000+ entries representing historical parking patterns.
              The model considers 3 key features:
            </p>
            <ul style={{ fontSize: '0.8rem', marginLeft: '20px', marginTop: '10px', color: 'var(--text-muted)' }}>
              <li><strong>Time of Day</strong>: Peaks during work hours (9-18).</li>
              <li><strong>Day of Week</strong>: Weekends vs Weekdays.</li>
              <li><strong>Live Occupancy</strong>: How full the parking is <em>right now</em>.</li>
            </ul>
            <p style={{ fontSize: '0.85rem', marginTop: '10px' }}>
              It predicts the probability of finding a slot based on these environmental factors.
            </p>
          </div>

          {/* AI/ML Panel */}
          <div className="panel">
            <h3><BrainCircuit size={18} /> Run ML Predictor</h3>
            <div className="form">
              <label>Time (0-23): <input type="number" value={formData.time_of_day} onChange={e => setFormData({...formData, time_of_day: parseInt(e.target.value)})}/></label>
              <label>Day (0-6): 
                <select value={formData.day_of_week} onChange={e => setFormData({...formData, day_of_week: parseInt(e.target.value)})}>
                  <option value="0">Monday</option>
                  <option value="1">Tuesday</option>
                  <option value="2">Wednesday</option>
                  <option value="3">Thursday</option>
                  <option value="4">Friday</option>
                  <option value="5">Saturday</option>
                  <option value="6">Sunday</option>
                </select>
              </label>
              <label>Model: 
                <select value={formData.model_name} onChange={e => setFormData({...formData, model_name: e.target.value})}>
                  <option value="random_forest">Random Forest (Robust)</option>
                  <option value="logistic">Logistic Regression</option>
                  <option value="knn">K-Nearest Neighbors</option>
                  <option value="ann">Neural Network (MLP)</option>
                  <option value="svm">Support Vector Machine (SVM)</option>
                  <option value="decision_tree">Decision Tree</option>
                  <option value="kmeans">K-Means Clustering</option>
                </select>
              </label>
              <div className="row">
                <button onClick={handlePredict} className="full"><Activity size={16} /> Predict Availability</button>
              </div>
              <button 
                onClick={handleGeneratePlots} 
                className="full secondary" 
                style={{ marginTop: '10px' }}
              >
                <BarChart2 size={16} /> {showPlots ? "Update ML Analytics" : "View ML Analytics"}
              </button>
            </div>

            {prediction && (
              <div className="result">
                <strong>ML Prediction:</strong> {prediction.prediction === 1 ? 'Likely Available' : 'Likely Full'}
                <div style={{ fontSize: '0.8rem' }}>Confidence: { (prediction.probability_available * 100).toFixed(1) }%</div>
              </div>
            )}

            {showPlots && (
              <div className="plots-container" style={{ marginTop: '20px' }}>
                <h4>ML Insights & Analytics</h4>
                <div className="plot-item" style={{ marginBottom: '15px' }}>
                  <img 
                    src={`${API_URL}/plots/model_accuracy_comparison.png?t=${plotTimestamp}`} 
                    alt="Accuracy" 
                    style={{ width: '100%', borderRadius: '8px', border: '1px solid var(--border)' }} 
                  />
                </div>
                <div className="plot-item" style={{ marginBottom: '15px' }}>
                  <img 
                    src={`${API_URL}/plots/feature_importance.png?t=${plotTimestamp}`} 
                    alt="Importance" 
                    style={{ width: '100%', borderRadius: '8px', border: '1px solid var(--border)' }} 
                  />
                </div>
                <div className="plot-item" style={{ marginBottom: '15px' }}>
                  <img 
                    src={`${API_URL}/plots/kmeans_elbow_method.png?t=${plotTimestamp}`} 
                    alt="Elbow Method" 
                    style={{ width: '100%', borderRadius: '8px', border: '1px solid var(--border)' }} 
                  />
                </div>
                <button className="full secondary" onClick={() => setShowPlots(false)}>Close Analytics</button>
              </div>
            )}
          </div>

          {/* Stats & Parked Cars */}
          <div className="panel">
            <h3><CarFront size={18} /> System Stats</h3>
            <p>Live Occupancy Rate: <strong>{(occupancyRate * 100).toFixed(1)}%</strong></p>
            {stats && (
              <div style={{ marginTop: '10px', padding: '8px', background: 'rgba(0,0,0,0.03)', borderRadius: '4px' }}>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  Last Path for {stats.carId ? `Car #${stats.carId}` : 'Vehicle'} ({stats.algorithm}):
                </div>
                <div>Cost: <strong>{stats.cost} steps</strong></div>
                <div>Est. Time: <strong style={{ color: 'var(--accent)' }}>{(stats.cost * 30 / 60).toFixed(1)} mins</strong></div>
              </div>
            )}
            
            <h4 style={{ marginTop: '15px' }}>Parked Vehicles ({parkedCars.length})</h4>
            <div className="car-list">
              {parkedCars.map((car, i) => (
                <span key={i} className="badge" title={car.id}>{car.id} @ ({car.row},{car.col})</span>
              ))}
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
