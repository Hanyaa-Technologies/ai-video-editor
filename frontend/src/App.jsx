import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';

// Import all the necessary components
import VideoUploader from './components/VideoUploader';
import VideoPreview from './components/VideoPreview';
import ModelSelector from './components/ModelSelector';
import PromptInput from './components/PromptInput';
import OutputPreview from './components/OutputPreview';
import ModeSwitcher from './components/ModeSwitcher';
import Timeline from './components/Timeline';
import MaskingEditor from './components/MaskingEditor';
import FaceSwapPanel from './components/FaceSwapPanel';

const API_URL = 'http://localhost:8000';

function App() {
  // --- STATE MANAGEMENT ---
  const [mode, setMode] = useState('edit');
  const [files, setFiles] = useState([]);
  const [videoUrl, setVideoUrl] = useState(null);
  const [models, setModels] = useState({});
  const [selectedModel, setSelectedModel] = useState('');
  const [prompt, setPrompt] = useState('');
  const [history, setHistory] = useState([]);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  
  const [jobId, setJobId] = useState(null);
  const [jobStatus, setJobStatus] = useState(null);
  const [outputVideoUrl, setOutputVideoUrl] = useState(null);
  const [outputFilename, setOutputFilename] = useState('');
  const [outputDownloadUrl, setOutputDownloadUrl] = useState(null);

  const [analysisData, setAnalysisData] = useState(null);
  const [videoDuration, setVideoDuration] = useState(0);

  const [isMasking, setIsMasking] = useState(false);
  const [currentFrameUrl, setCurrentFrameUrl] = useState(null);
  const videoPreviewRef = useRef(null);

  const [sourceFace, setSourceFace] = useState(null);
  const [targetVideo, setTargetVideo] = useState(null);

  // --- useEffect Hooks ---

  // Fetch models for 'generate' mode
  useEffect(() => {
    if (mode === 'generate') {
      const fetchModels = async () => {
        try {
          const response = await axios.get(`${API_URL}/models`);
          setModels(response.data);
        } catch (error) { console.error("Failed to fetch models:", error); }
      };
      fetchModels();
    }
  }, [mode]);

  // --- CORRECTED POLLING LOGIC ---
  useEffect(() => {
    // Only run this effect if we have a job ID.
    if (!jobId) return;

    // We start polling immediately after getting a job ID.
    // The 'status' itself will be updated inside the interval.
    let statusEndpoint = '';
    if (mode === 'generate') statusEndpoint = `/generate/status/${jobId}`;
    else if (mode === 'faceswap') statusEndpoint = `/faceswap/status/${jobId}`;
    else statusEndpoint = `/process/status/${jobId}`;
    
    const intervalId = setInterval(async () => {
      try {
        const response = await axios.get(`${API_URL}${statusEndpoint}`);
        
        // Update the status
        setJobStatus(response.data);
        
        // If the job is finished, clean up and set final state
        if (response.data.status === 'complete' || response.data.status === 'failed') {
          if (response.data.status === 'complete') {
            const filename = response.data.output_filename;
            const folder = mode === 'generate' ? 'generated_videos' : 'output_videos';

            setOutputVideoUrl(response.data.full_output_url);
            setOutputDownloadUrl(`${API_URL}/download/${folder}/${filename}`);
            setOutputFilename(filename);

            // Clear the job ID to stop this effect from running again
            setJobId(null); 
          }
          clearInterval(intervalId);
        }
      } catch (error) {
        console.error("Polling error:", error);
        setJobStatus({ status: 'failed', error: 'Failed to get job status.' });
        clearInterval(intervalId);
      }
    }, 3000);

    // Cleanup function to stop polling if the component unmounts
    return () => clearInterval(intervalId);
    
  }, [jobId, mode]); // The dependency array is now correct

  // Create preview for uploaded video
  useEffect(() => {
    if (files.length > 0) {
      const url = URL.createObjectURL(files[0]);
      setVideoUrl(url);
      return () => URL.revokeObjectURL(url);
    } else { setVideoUrl(null); }
  }, [files]);
  
  // Poll for analysis data for the Smart Timeline
  useEffect(() => {
    if (mode === 'edit' && files.length === 1) {
      const videoFile = files[0];
      setIsAnalyzing(true);
      setAnalysisData(null);

      const videoElement = document.createElement('video');
      videoElement.preload = 'metadata';
      videoElement.onloadedmetadata = () => {
        setVideoDuration(videoElement.duration);
      };
      videoElement.src = URL.createObjectURL(videoFile);

      const pollAnalysis = async () => {
        try {
          const safeFilename = encodeURIComponent(videoFile.name);
          const response = await axios.get(`${API_URL}/analysis/${safeFilename}`);
          if (response.data) {
            setAnalysisData(response.data);
            setIsAnalyzing(false);
            clearInterval(pollInterval);
          }
        } catch (error) {
          console.log("Analysis data not ready yet...");
        }
      };
      const pollInterval = setInterval(pollAnalysis, 5000);
      const timeoutId = setTimeout(() => { clearInterval(pollInterval); setIsAnalyzing(false); }, 120000);

      return () => {
        clearInterval(pollInterval);
        clearTimeout(timeoutId);
      };
    } else {
      setAnalysisData(null);
      setIsAnalyzing(false);
    }
  }, [files, mode]);
  
  // --- HANDLER FUNCTIONS ---
  
  const resetOutputState = () => {
      setJobId(null);
      setJobStatus(null);
      setOutputVideoUrl(null);
      setOutputDownloadUrl(null);
      setOutputFilename('');
  };

  const handleMarkerClick = (timestamp) => {
      setPrompt(prev => `${prev} at ${timestamp.toFixed(1)}s `);
  };

  const handleVideoSelect = (fileList) => {
    setFiles(Array.from(fileList));
    resetOutputState();
    setAnalysisData(null);
    setHistory([]);
    setPrompt('');
  };
  
  const handleExecute = async () => {
    resetOutputState(); // Clear previous results
    
    const formData = new FormData();
    formData.append('prompt', prompt);
    formData.append('history', JSON.stringify(history));

    let endpoint = '';
    if (mode === 'edit') {
      if (files.length === 0) { alert("Please upload a video to edit."); return; }
      files.forEach(file => formData.append('files', file));
      endpoint = '/process';
    } else {
      if (!selectedModel) { alert("Please select a model to generate with."); return; }
      formData.append('model_id', selectedModel);
      endpoint = '/generate';
    }

    try {
      const response = await axios.post(`${API_URL}${endpoint}`, formData);
      setHistory([...history, { role: 'user', content: prompt }]);
      // --- ONLY set the Job ID to trigger the polling effect ---
      setJobId(response.data.job_id);
      setPrompt('');
    } catch (error) {
      const errorMsg = error.response ? JSON.stringify(error.response.data.detail, null, 2) : error.message;
      setJobStatus({ status: 'failed', error: errorMsg });
    }
  };

  const handleFaceSwapExecute = async () => {
    if (!sourceFace || !targetVideo) { alert("Missing files."); return; }
    resetOutputState();
    
    const formData = new FormData();
    formData.append('source_face', sourceFace);
    formData.append('target_video', targetVideo);
    
    try {
      const response = await axios.post(`${API_URL}/faceswap`, formData);
      setJobId(response.data.job_id);
    } catch (error) {
      const errorMsg = error.response ? JSON.stringify(error.response.data.detail, null, 2) : error.message;
      setJobStatus({ status: 'failed', error: errorMsg });
    }
  };

  // Masking Placeholders
  const handleMaskingComplete = async () => { /* ... */ };
  const handleMaskingCancel = () => { setIsMasking(false); };
 
  const isProcessing = jobStatus && (jobStatus.status === 'processing' || jobStatus.status === 'queued');
 
  return (
    <div className="min-h-screen bg-gray-50 flex flex-col items-center py-10 font-sans text-gray-900">
      <header className="mb-8">
        <h1 className="text-4xl font-extrabold text-gray-900 tracking-tight">AI Video Editor</h1>
      </header>
      
      <ModeSwitcher mode={mode} setMode={setMode} />

      <main className="w-full max-w-7xl flex flex-col md:flex-row justify-center items-start gap-8 px-4 mt-6">
        
        {/* LEFT COLUMN */}
        <div className="flex-1 max-w-md flex flex-col gap-6 w-full">
          {mode === 'edit' && (
            <>
              <VideoUploader files={files} onVideoSelect={handleVideoSelect} disabled={isProcessing} multiple={true} />
              {files.length > 0 && <PromptInput prompt={prompt} setPrompt={setPrompt} onGenerate={handleExecute} disabled={isProcessing} />}
            </>
          )}
          {mode === 'generate' && (
            <>
              <ModelSelector models={models} selectedModel={selectedModel} onModelChange={setSelectedModel} disabled={isProcessing} />
              {selectedModel && <PromptInput prompt={prompt} setPrompt={setPrompt} onGenerate={handleExecute} disabled={isProcessing} />}
            </>
          )}
          {mode === 'faceswap' && (
            <FaceSwapPanel 
                onSourceSelect={(e) => setSourceFace(e.target.files[0])}
                onTargetSelect={(e) => setTargetVideo(e.target.files[0])}
                onExecute={handleFaceSwapExecute}
                sourceName={sourceFace?.name}
                targetName={targetVideo?.name}
                disabled={isProcessing}
            />
          )}
        </div>

        {/* RIGHT COLUMN */}
        <div className="flex-1 max-w-xl w-full">
          {mode === 'edit' && <VideoPreview videoUrl={videoUrl} videoRef={videoPreviewRef} />}
          
          {isAnalyzing && (
            <div className="mt-4 p-3 bg-yellow-50 border border-yellow-200 rounded-lg flex items-center justify-center gap-2">
                <div className="w-4 h-4 border-2 border-yellow-600 border-t-transparent rounded-full animate-spin"></div>
                <p className="text-sm font-medium text-yellow-800">Analyzing video content...</p>
            </div>
          )}
          
          <Timeline analysisData={analysisData} duration={videoDuration} onMarkerClick={handleMarkerClick} />
 
          {isProcessing && (
            <div className="mt-6 p-6 bg-blue-50 border border-blue-100 rounded-xl flex flex-col items-center animate-pulse">
               <p className="font-bold text-blue-800 text-lg">Processing...</p>
               <p className="text-blue-600 text-sm mt-1">Status: {jobStatus?.status}</p>
            </div>
          )}
          
          {jobStatus?.status === 'complete' && (
            <OutputPreview 
              previewUrl={outputVideoUrl} 
              downloadUrl={outputDownloadUrl} 
              filename={outputFilename} 
            />
          )}
          
          {jobStatus?.status === 'failed' && (
            <div className="mt-6 p-4 bg-red-50 border border-red-200 rounded-lg">
                <p className="font-bold text-red-800">Task Failed</p>
                <pre className="text-xs text-red-600 mt-2 whitespace-pre-wrap overflow-auto max-h-40">{jobStatus.error}</pre>
            </div>
          )}
        </div>
      </main>
      
      {isMasking && <MaskingEditor frameUrl={currentFrameUrl} onComplete={handleMaskingComplete} onCancel={handleMaskingCancel} />}
    </div>
  );
}
 
export default App;