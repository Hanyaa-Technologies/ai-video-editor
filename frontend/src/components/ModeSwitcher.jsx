import React from 'react';

function ModeSwitcher({ mode, setMode }) {
  return (
    <div className="flex justify-center mb-8">
      <div className="bg-white p-1 rounded-lg shadow-md flex space-x-1">
        <button
          onClick={() => setMode('generate')}
          className={`px-4 py-2 text-sm font-semibold rounded-md transition-colors ${
            mode === 'generate' ? 'bg-blue-500 text-white' : 'text-gray-600 hover:bg-gray-100'
          }`}
        >
          Generate Video
        </button>
        <button
          onClick={() => setMode('edit')}
          className={`px-4 py-2 text-sm font-semibold rounded-md transition-colors ${
            mode === 'edit' ? 'bg-blue-500 text-white' : 'text-gray-600 hover:bg-gray-100'
          }`}
        >
          Edit My Video
        </button>
        
        {/* --- THIS WAS MISSING --- */}
        <button
          onClick={() => setMode('faceswap')}
          className={`px-4 py-2 text-sm font-semibold rounded-md transition-colors ${
            mode === 'faceswap' ? 'bg-blue-500 text-white' : 'text-gray-600 hover:bg-gray-100'
          }`}
        >
          AI Face Swap
        </button>
        {/* ------------------------ */}
        
      </div>
    </div>
  );
}

export default ModeSwitcher;