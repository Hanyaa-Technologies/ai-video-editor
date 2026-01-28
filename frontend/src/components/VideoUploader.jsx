import React, { useRef } from 'react';

function VideoUploader({ files, onVideoSelect, disabled, multiple = true }) {
  const fileInputRef = useRef(null);

  // Handle manual file selection via click
  const handleFileChange = (event) => {
    const selectedFiles = event.target.files;
    if (selectedFiles && selectedFiles.length > 0) {
      onVideoSelect(selectedFiles);
    }
  };

  // Handle Drag Over (Prevent default browser behavior)
  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };

  // Handle Drop
  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!disabled && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      // Filter only videos if you want strict checking, or just pass them through
      onVideoSelect(e.dataTransfer.files);
    }
  };

  return (
    <div className="w-full max-w-md p-6 bg-white rounded-lg shadow-lg">
      <h2 className="text-xl font-semibold mb-4 text-center text-gray-800">1. Upload Your Video(s)</h2>
      <p className="text-sm text-gray-500 mb-4 text-center">
        Select files to edit.
      </p>
      
      {/* Custom Styled Dropzone */}
      <div 
        className={`border-2 border-dashed border-gray-300 rounded-lg p-8 text-center bg-gray-50 transition-colors 
          ${disabled ? 'opacity-50 cursor-not-allowed' : 'hover:border-blue-500 cursor-pointer hover:bg-blue-50'}`}
        onDragOver={handleDragOver}
        onDrop={handleDrop}
        onClick={() => !disabled && fileInputRef.current.click()}
      >
        {/* Hidden Input Element */}
        <input
          type="file"
          ref={fileInputRef}
          accept="video/*"
          multiple={multiple} // Enables multi-select
          onChange={handleFileChange}
          disabled={disabled}
          className="hidden" // Hides the default ugly input
        />
        
        <div className="flex flex-col items-center gap-3">
          {/* Cloud Icon */}
          <svg className="w-12 h-12 text-blue-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"></path>
          </svg>
          
          {/* Dynamic Text based on selection */}
          {files && files.length > 0 ? (
            <div>
              <p className="text-sm font-bold text-blue-700">
                {files.length === 1 
                  ? files[0].name 
                  : `${files.length} files selected`
                }
              </p>
              <p className="text-xs text-gray-500 mt-1">Click or drag to change</p>
            </div>
          ) : (
            <div>
              <p className="text-sm font-medium text-gray-900">
                Click to upload video(s)
              </p>
              <p className="text-xs text-gray-500 mt-1">
                or drag and drop here
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default VideoUploader;