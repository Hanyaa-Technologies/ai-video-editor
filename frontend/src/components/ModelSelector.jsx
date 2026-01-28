import React from 'react';

function ModelSelector({ models, selectedModel, onModelChange, disabled }) {
  return (
    <div className="w-full max-w-md p-6 bg-white rounded-lg shadow-md">
      <h2 className="text-xl font-semibold mb-4 text-center">1. Select a Model</h2>
      <select
        value={selectedModel}
        onChange={(e) => onModelChange(e.target.value)}
        disabled={disabled}
        className="block w-full p-2 border border-gray-300 rounded-md"
      >
        <option value="" disabled>Choose a model...</option>
        {Object.entries(models).map(([id, { name, description }]) => (
          <option key={id} value={id}>{name}</option>
        ))}
      </select>
      {selectedModel && models[selectedModel] && (
        <p className="text-sm text-gray-500 mt-2">{models[selectedModel].description}</p>
      )}
    </div>
  );
}

export default ModelSelector;