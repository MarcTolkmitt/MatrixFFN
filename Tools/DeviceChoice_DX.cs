/* ====================================================================
   Copyright 2024-2026 Marc Tolkmitt

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
==================================================================== */

using System;
using System.Collections.Generic;

namespace MatrixFFN.Tools
{
    /// <summary>
    /// The choice of the device for the DirectX classes ( 'MatrixDX' ),
    /// built like 'DeviceChoice_ILGPU'. They share one 'AcceleratorDX', so the
    /// choice is set once with 'MatrixDX.deviceChoice' before the first
    /// 'MatrixDX'.
    /// <para>All these classes calculate in 'double': a graphics card without
    /// 'double' ( Direct3D 12 'DoublePrecisionFloatShaderOps' false, e.g. some
    /// Intel graphics ) is never chosen, because its pipelines would fail.</para>
    /// <para>'DeviceKind.CPU' is WARP, the software device of Windows: it runs
    /// on every Windows, calculates in 'double' and is slow.</para>
    /// <para>Default ( new DeviceChoice_DX( ) ): 'Auto', first graphics card
    /// with 'double', else WARP.</para>
    /// </summary>
    public struct DeviceChoice_DX
    {
        /// <summary>
        /// created on: 18.12.26
        /// last edit: 18.12.26
        /// </summary>
        public static readonly Version version = new("0.1");

        /// <summary>
        /// kind of device: Auto, GPU or CPU ( = WARP )
        /// </summary>
        public DeviceKind kind;
        /// <summary>
        /// number among the graphics cards that can calculate in 'double'
        /// ( 0 = the first in the order of DXGI ); for 'Auto' and 'GPU'
        /// </summary>
        public int gpuNumber;

        /// <summary>
        /// constructor with the kind and the number of the graphics card
        /// </summary>
        /// <param name="inKind">Auto, GPU or CPU ( = WARP )</param>
        /// <param name="inGpuNumber">number among the graphics cards with 'double', 0 = first</param>
        public DeviceChoice_DX( DeviceKind inKind, int inGpuNumber = 0 )
        {
            kind = inKind;
            gpuNumber = inGpuNumber;

        }   // end: DeviceChoice_DX ( constructor )

        /// <summary>
        /// Chooses the adapter after 'kind' and 'gpuNumber' out of the list
        /// of 'AcceleratorDX.Adapters( )'.
        /// </summary>
        /// <param name="adapters">all adapters, WARP is the last one</param>
        /// <returns>the chosen adapter</returns>
        /// <exception cref="InvalidOperationException">no fitting adapter</exception>
        public AdapterDX ChooseAdapter( IReadOnlyList<AdapterDX> adapters )
        {
            AdapterDX? warp = null;
            List<AdapterDX> gpus = new List<AdapterDX>( );
            foreach ( AdapterDX adapter in adapters )
            {   // graphics cards with 'double' and WARP
                if ( adapter.isWarp )
                    warp = adapter;
                else if ( adapter.hasDouble )
                    gpus.Add( adapter );

            }   // end: graphics cards with 'double' and WARP
            if ( kind == DeviceKind.CPU )
            {   // WARP
                if ( warp == null )
                    throw new InvalidOperationException(
                        "DeviceChoice_DX.ChooseAdapter: WARP ( software device of Windows ) not found, Abort!" );
                return ( warp );

            }   // end: WARP
            if ( ( gpuNumber >= 0 ) && ( gpuNumber < gpus.Count ) )
                return ( gpus[ gpuNumber ] );
            if ( ( kind == DeviceKind.Auto ) && ( gpuNumber == 0 ) && ( warp != null ) )
                return ( warp );
            throw new InvalidOperationException(
                $"DeviceChoice_DX.ChooseAdapter: no graphics card number {gpuNumber} that can calculate in 'double', "
                + $"found {gpus.Count}; choose 'DeviceKind.CPU' ( WARP ) or another number" );

        }   // end: ChooseAdapter

    }   // end: struct DeviceChoice_DX

}   // end: namespace MatrixFFN.Tools
