import React from 'react';

function MaskingEditor({ frameUrl, onComplete, onCancel }) {
  return (
    <div className="fixed inset-0 bg-black bg-opacity-75 flex items-center justify-center z-50">
      <div className="bg-white p-4 rounded-lg shadow-xl max-w-2xl w-full">
        <h2 className="text-xl font-bold mb-4 text-gray-800">Magic Eraser (Coming Soon)</h2>
        
        <div className="mb-4 flex justify-center bg-gray-100 rounded-lg overflow-hidden border border-gray-300">
            {frameUrl ? (
                <img src={frameUrl} alt="Frame to edit" className="max-h-[60vh] object-contain" />
            ) : (
                <div className="p-10 text-gray-400">No frame selected</div>
            )}
        </div>

        <div className="flex justify-end gap-3">
            <button 
                onClick={onCancel}
                className="px-4 py-2 bg-gray-200 text-gray-700 rounded hover:bg-gray-300 transition-colors"
            >
                Cancel
            </button>
            <button 
                disabled
                className="px-4 py-2 bg-blue-500 text-white rounded opacity-50 cursor-not-allowed"
            >
                Apply Mask
            </button>
        </div>
      </div>
    </div>
  );
}

export default MaskingEditor;