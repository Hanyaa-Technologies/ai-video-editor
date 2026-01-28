import React from 'react';

function VideoPreview({ videoUrl, videoRef }) {
  if (!videoUrl) {
    return (
      <div className="w-full max-w-lg p-6 flex items-center justify-center bg-gray-200 rounded-lg shadow-inner border-2 border-dashed border-gray-400" style={{ height: '360px' }}>
        <p className="text-gray-500 font-medium">Your video preview will appear here</p>
      </div>
    );
  }

  return (
    <div className="w-full max-w-lg p-2 bg-white rounded-lg shadow-lg">
      <h3 className="text-lg font-semibold text-center mb-2 text-gray-700">Input Preview</h3>
      <video ref={videoRef} key={videoUrl} controls className="w-full rounded-md">
        <source src={videoUrl} type="video/mp4" />
        Your browser does not support the video tag.
      </video>
    </div>
  );
}

export default VideoPreview;