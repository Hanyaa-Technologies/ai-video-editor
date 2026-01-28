// frontend/src/components/OutputPreview.jsx

import React from 'react';

function OutputPreview({ previewUrl, downloadUrl, filename }) {
  if (!previewUrl) {
    return null;
  }

  return (
    <div className="w-full max-w-lg mt-8">
      <h2 className="text-2xl font-semibold mb-4 text-center text-gray-800">3. Your Edited Video</h2>
      <div className="p-2 bg-white rounded-lg shadow-lg">
        <video key={previewUrl} controls className="w-full rounded-md">
          <source src={previewUrl} type="video/mp4" />
          Your browser does not support the video tag.
        </video>
        
        <a
          href={downloadUrl}
          download={filename || 'edited-video.mp4'}
          className="mt-4 block w-full text-center bg-blue-600 text-white font-bold px-4 py-3 rounded-lg hover:bg-blue-700 transition-colors"
        >
          Download Video
        </a>
      </div>
    </div>
  );
}

export default OutputPreview;