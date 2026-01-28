import React from 'react';

// The prop 'onExecute' has been renamed to 'onGenerate' to match App.jsx
function PromptInput({ prompt, setPrompt, onGenerate, disabled }) {
  return (
    <div className="w-full max-w-md p-6 mt-6 bg-white rounded-lg shadow-md">
      <h2 className="text-xl font-semibold mb-4 text-center">Enter a Prompt</h2>
      <textarea
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        disabled={disabled}
        className="w-full p-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-indigo-500 focus:border-indigo-500"
        rows="4"
        placeholder="e.g., trim from 5 to 10s and add a vintage effect"
      />
      <button
        onClick={onGenerate} // <-- This now correctly uses the onGenerate prop
        disabled={disabled}
        className="mt-4 w-full bg-blue-500 text-white font-semibold px-4 py-2 rounded hover:bg-blue-600 transition-colors disabled:bg-gray-400"
      >
        Execute
      </button>
    </div>
  );
}

export default PromptInput;