// frontend/src/components/ActionPanel.jsx

import React from 'react';

// The component now accepts two different handlers: onExecute and onGenerate
function ActionPanel({ prompt, setPrompt, onExecute, onGenerate, disabled, hasVideo }) {
  return (
    <div className="w-full max-w-md p-6 mt-6 bg-white rounded-lg shadow-lg">
      <h2 className="text-xl font-semibold mb-4 text-center text-gray-800">2. Give an AI Command</h2>
      
      <div className="flex flex-col space-y-4">
        <textarea
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          disabled={disabled}
          className="w-full p-3 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
          rows="3"
          placeholder="e.g., trim from 5 to 10s OR a horse running on a beach"
        />

        {/* --- SEPARATE BUTTONS --- */}

        {/* 1. EDIT Button: Only shown if a video has been uploaded */}
        {hasVideo && (
            <button
              onClick={onExecute}
              disabled={disabled}
              className="w-full bg-green-600 text-white font-bold px-4 py-3 rounded-lg hover:bg-green-700 transition-colors disabled:bg-gray-400"
            >
              Edit Uploaded Video
            </button>
        )}

        {/* 2. GENERATE Button: Always shown */}
        <button
          onClick={onGenerate}
          disabled={disabled}
          className="w-full bg-purple-600 text-white font-bold px-4 py-3 rounded-lg hover:bg-purple-700 transition-colors disabled:bg-gray-400"
        >
          Generate New Video from Prompt
        </button>
        
        {/* ----------------------- */}
      </div>
    </div>
  );
}

export default ActionPanel;