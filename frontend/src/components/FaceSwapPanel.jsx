import React from 'react';

function FaceSwapPanel({ onSourceSelect, onTargetSelect, onExecute, sourceName, targetName, disabled }) {
  return (
    <div className="w-full max-w-md p-6 bg-white rounded-lg shadow-md border border-gray-100">
      <h2 className="text-xl font-semibold mb-6 text-center text-gray-800">AI Face Swap</h2>
      
      {/* 1. Source Image Input */}
      <div className="mb-6">
        <label className="block text-sm font-medium text-gray-700 mb-2">1. Source Face Image</label>
        <div className="relative">
            <input 
                type="file" 
                accept="image/*" 
                onChange={onSourceSelect} 
                disabled={disabled} 
                className="block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-md file:border-0 file:text-sm file:font-semibold file:bg-indigo-50 file:text-indigo-700 hover:file:bg-indigo-100"
            />
        </div>
        {sourceName && <p className="text-xs text-green-600 mt-2 font-medium">✓ Loaded: {sourceName}</p>}
      </div>

      {/* 2. Target Video Input */}
      <div className="mb-8">
        <label className="block text-sm font-medium text-gray-700 mb-2">2. Target Video</label>
        <div className="relative">
            <input 
                type="file" 
                accept="video/*" 
                onChange={onTargetSelect} 
                disabled={disabled} 
                className="block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-md file:border-0 file:text-sm file:font-semibold file:bg-indigo-50 file:text-indigo-700 hover:file:bg-indigo-100"
            />
        </div>
        {targetName && <p className="text-xs text-green-600 mt-2 font-medium">✓ Loaded: {targetName}</p>}
      </div>

      <button 
        onClick={onExecute} 
        disabled={disabled} 
        className={`w-full py-3 rounded-lg font-bold text-white transition-all transform hover:scale-[1.02] ${
            disabled ? 'bg-gray-400 cursor-not-allowed' : 'bg-gradient-to-r from-indigo-600 to-purple-600 hover:from-indigo-700 hover:to-purple-700 shadow-lg'
        }`}
      >
        {disabled ? 'Processing...' : 'Execute Face Swap'}
      </button>
    </div>
  );
}

export default FaceSwapPanel;